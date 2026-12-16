"""Dynamics model on the pre-collected expert dataset: 5 steps of state / action history -> next state.

    python scripts/safety_methods/train_dynamics.py dataset_dir=<dir> out_dir=<dir>

State s_t (no reference-trajectory quantities), env frame (the ladder stands at a fixed place of every env):
    root_pos [3], root_quat [4] (w >= 0), root_lin_vel [3], root_ang_vel [3] (world), joint_pos [J], joint_vel [J]
Input: [s_{t-4}, a_{t-4}, ..., s_t, a_t] (a_t = the action applied in the step t -> t + 1) + the episode's ladder
cuboid poses (context). Output: s_{t+1} - s_t, normalized per dimension; MLP, MSE.

Training windows: frames t - 4 .. t + 1 of one episode (no reset frame inside) whose predicted step t -> t + 1 has
no push applied (the push is random and unpredictable from the state). Windows with a push in their history are
kept: the states after a push are ordinary dynamics. 90 / 10 split by env column; val: 1-step error per state part
and open-loop rollout error over `rollout_steps` push-free steps with the recorded actions.
"""
import json
import os
import sys
import time

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from active_adaptation.safety_methods.data import SafetyDataset  # noqa: E402
from scripts.safety_methods.common import abspath, atomic_save, init_wandb  # noqa: E402

STATE_PARTS = ["root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel"]


def load_state(ds: SafetyDataset):
    parts = []
    for k in STATE_PARTS:
        a = torch.from_numpy(np.asarray(ds.arr(k), dtype=np.float32))
        if k == "root_quat":
            a = torch.where(a[..., :1] < 0, -a, a)
        parts.append(a)
    sizes = [p.shape[-1] for p in parts]
    return torch.cat(parts, -1), sizes


class DynamicsModel(nn.Module):
    def __init__(self, in_dim, out_dim, hidden, dropout=0.0):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def window_mask(ep_t, done, push, H):
    """[T, N] bool: frame t can be predicted from frames t-H+1..t (same episode, real observations) into t+1."""
    T, N = ep_t.shape
    ok = (ep_t >= H) & ~done & ~push
    ok[-1] = False
    return ok


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_dynamics", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg.seed))
    ds = SafetyDataset(abspath(cfg.dataset_dir))
    H = int(cfg.history)
    s, sizes = load_state(ds)                                         # [T, N, S]
    a = torch.from_numpy(np.asarray(ds.arr("action"), dtype=np.float32))  # [T, N, A]
    ctx = torch.cat([torch.from_numpy(np.asarray(ds.arr("ladder_pos"), dtype=np.float32)).flatten(2),
                     torch.from_numpy(np.asarray(ds.arr("ladder_quat"), dtype=np.float32)).flatten(2)], -1)
    ep_t = torch.from_numpy(np.asarray(ds.arr("ep_t"))).long()
    done = torch.from_numpy(np.asarray(ds.arr("terminated")) | np.asarray(ds.arr("truncated")))
    push = torch.from_numpy(np.asarray(ds.arr("push_in_step")))
    T, N, S = s.shape
    A, C = a.shape[-1], ctx.shape[-1]
    ok = window_mask(ep_t, done, push, H)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(int(cfg.seed)))
    n_val = max(1, int(round(N * float(cfg.val_frac))))
    is_val = torch.zeros(N, dtype=torch.bool)
    is_val[perm[:n_val]] = True
    tr_idx = (ok & ~is_val[None]).nonzero()
    va_idx = (ok & is_val[None]).nonzero()
    # normalization (train windows)
    sa = torch.cat([s, a], -1)
    m_tr = ok & ~is_val[None]
    sa_mean, sa_std = sa[m_tr].mean(0), sa[m_tr].std(0).clamp_min(1e-4)
    c_mean, c_std = ctx[m_tr].mean(0), ctx[m_tr].std(0).clamp_min(1e-4)
    ds_all = s[1:] - s[:-1]
    d_mean, d_std = ds_all[m_tr[:-1]].mean(0), ds_all[m_tr[:-1]].std(0).clamp_min(1e-5)
    sa, ctx, s = sa.to(dev), ctx.to(dev), s.to(dev)
    sa_mean, sa_std, c_mean, c_std, d_mean, d_std = (x.to(dev) for x in (sa_mean, sa_std, c_mean, c_std, d_mean, d_std))
    tr_idx, va_idx = tr_idx.to(dev), va_idx.to(dev)
    in_dim = H * (S + A) + C
    model = DynamicsModel(in_dim, S, list(cfg.hidden), float(cfg.dropout)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    steps = int(cfg.steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=float(cfg.lr) * 0.05)
    hist = torch.arange(-H + 1, 1, device=dev)

    def inputs(t, n, sa_src=None):
        src = sa if sa_src is None else sa_src
        w = src[(t[:, None] + hist[None]), n[:, None]]               # [B, H, S + A]
        w = ((w - sa_mean) / sa_std).flatten(1)
        return torch.cat([w, (ctx[t, n] - c_mean) / c_std], -1)

    def target(t, n):
        return (s[t + 1, n] - s[t, n] - d_mean) / d_std

    run = init_wandb(cfg, out_dir, cfg.wandb.name or f"dynamics_{cfg.run_name}", OmegaConf.to_container(cfg))
    info = {"train_windows": len(tr_idx), "val_windows": len(va_idx), "excluded_push_steps": int(push.sum()),
            "state_dim": S, "action_dim": A, "context_dim": C}
    print(f"[dynamics] {info}", flush=True)
    run.summary.update({f"data/{k}": v for k, v in info.items()})
    bounds = np.cumsum([0] + sizes)

    @torch.no_grad()
    def evaluate():
        model.eval()
        sel = va_fixed
        t, n = sel[:, 0], sel[:, 1]
        err = model(inputs(t, n)) - target(t, n)
        out = {"val_mse_norm": float((err ** 2).mean())}
        raw = err * d_std   # error of s_{t+1} in state units
        for k, lo, hi in zip(STATE_PARTS, bounds[:-1], bounds[1:]):
            out[f"val_rmse/{k}"] = float(raw[:, lo:hi].pow(2).mean().sqrt())
        # open loop: windows with rollout_steps push-free in-episode steps ahead
        K = int(cfg.rollout_steps)
        okd = torch.from_numpy(ok.numpy()).to(dev)
        good = torch.ones(len(va_idx), dtype=torch.bool, device=dev)
        for k in range(K):
            tk = (va_idx[:, 0] + k).clamp_max(T - 1)
            good &= okd[tk, va_idx[:, 1]] & (va_idx[:, 0] + k < T - 1)
        sel = va_idx[good][:4096]
        if len(sel):
            t, n = sel[:, 0], sel[:, 1]
            buf = sa[(t[:, None] + torch.arange(-H + 1, K + 1, device=dev)[None]).clamp_max(T - 1), n[:, None]].clone()
            pred_s = s[t, n].clone()
            for k in range(K):
                w = ((buf[:, k:k + H] - sa_mean) / sa_std).flatten(1)
                d = model(torch.cat([w, (ctx[t, n] - c_mean) / c_std], -1)) * d_std + d_mean
                pred_s = pred_s + d
                q = pred_s[:, bounds[1]:bounds[2]]
                pred_s[:, bounds[1]:bounds[2]] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                buf[:, k + H, :S] = pred_s   # the recorded action stays
            true_s = s[(t + K).clamp_max(T - 1), n]
            e = pred_s - true_s
            for k, lo, hi in zip(STATE_PARTS, bounds[:-1], bounds[1:]):
                out[f"val_rollout{K}_rmse/{k}"] = float(e[:, lo:hi].pow(2).mean().sqrt())
            out["val_rollout_windows"] = int(len(sel))
        model.train()
        return out

    va_fixed = va_idx[torch.randperm(len(va_idx), generator=torch.Generator().manual_seed(1))[:50000].to(dev)]
    t0 = time.time()
    B = int(cfg.batch_size)
    ev, best = {}, float("inf")
    for step in range(1, steps + 1):
        sel = tr_idx[torch.randint(len(tr_idx), (B,), device=dev)]
        t, n = sel[:, 0], sel[:, 1]
        loss = ((model(inputs(t, n)) - target(t, n)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % int(cfg.log_every) == 0:
            run.log({"dynamics/train_mse_norm": loss.item(), "dynamics/lr": sched.get_last_lr()[0], "step": step})
        if step % int(cfg.eval_every) == 0 or step == steps:
            ev = evaluate()
            run.log({f"dynamics/{k}": v for k, v in ev.items()} | {"step": step})
            print(f"[dynamics] step {step} ({(time.time() - t0) / 60:.1f} min): " +
                  " ".join(f"{k}={v:.4g}" for k, v in ev.items()), flush=True)
            if ev["val_mse_norm"] >= best:
                continue
            best = ev["val_mse_norm"]   # keep the best validation checkpoint (the model overfits with long training)
            atomic_save({"model": model.state_dict(), "in_dim": in_dim, "state_dim": S, "hidden": list(cfg.hidden),
                         "dropout": float(cfg.dropout),
                         "history": H, "state_parts": STATE_PARTS, "state_sizes": sizes,
                         "sa_mean": sa_mean.cpu(), "sa_std": sa_std.cpu(), "ctx_mean": c_mean.cpu(), "ctx_std": c_std.cpu(),
                         "delta_mean": d_mean.cpu(), "delta_std": d_std.cpu(), "val": ev, "step": step,
                         "dataset_dir": abspath(cfg.dataset_dir),
                         "note": "input [s,a] x history (oldest first) + ladder context; output normalized s_{t+1}-s_t"},
                        os.path.join(out_dir, "dynamics.pt"))
    with open(os.path.join(out_dir, "dynamics_metrics.json"), "w") as f:
        json.dump({"data": info, "val_last": ev, "best_val_mse_norm": best}, f, indent=1)
    run.summary.update({f"dynamics/final_{k}": v for k, v in ev.items()})
    run.finish()


if __name__ == "__main__":
    main()
