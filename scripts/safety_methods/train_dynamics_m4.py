"""Dynamics model on the M4 SimDist dataset (collect_m4_dataset.py, model_data.py); decisions in simdist.md.

    python scripts/safety_methods/train_dynamics_m4.py --data <m4 dataset> --out <dir> [--multistep_k 25]

Same model and checkpoint format as train_dynamics.py (DynamicsModel; model_shield.Dynamics loads it): input
[s_{t-4}, a_{t-4}, ..., s_t, a_t] + the episode's initial ladder context, output the normalized s_{t+1} - s_t. Windows
that reach back before the episode's reset take the expert's pre-reset frames (the deployment hand-off).

Loss:
    multistep_k = 0   the 1-step loss of train_dynamics.py: MSE of the normalized delta
    multistep_k = K   open-loop rollout of K steps with the recorded actions (the model's own predictions fill the
                      history, quaternions renormalized as in model_shield.Dynamics.step), gradients through the
                      rollout; loss = mean_k mean_d ((s^_{t+k+1} - s_{t+k+1}) / (delta_std_d (k + 1)))^2. The k = 0 term
                      is exactly the 1-step loss; the (k + 1) keeps later steps O(1) when the error grows linearly.
Training windows: the K (or 1) predicted steps are recorded dynamics steps of one episode with no push applied.
Val (env columns, 90 / 10, seed 0): 1-step errors, and 25-step open-loop errors on all val windows, on hand-off windows
(ep_t < 5: the history holds expert frames) and on clean / noisy windows (no noise / some noise in the 25 steps).
The kept checkpoint is the one with the lowest 25-step open-loop error (state errors / state std, all val windows).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from active_adaptation.safety_methods.model_data import STATE_PARTS, ModelDataset  # noqa: E402
from scripts.safety_methods.common import atomic_save, init_wandb  # noqa: E402
from scripts.safety_methods.train_dynamics import DynamicsModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[1024, 1024, 512])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--multistep_k", type=int, default=0)
    ap.add_argument("--rollout_steps", type=int, default=25)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--eval_windows", type=int, default=8192)
    ap.add_argument("--data_device", default="cpu", help="cpu (pinned) | cuda")
    ap.add_argument("--max_shards", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb_mode", default="online")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    ds = ModelDataset(a.data, device=a.data_device, seed=a.seed, max_shards=a.max_shards)
    H, S, A = a.history, ds.S, ds.A
    C = ds.ctx.shape[-1]
    Kt = max(1, a.multistep_k)
    KR = a.rollout_steps
    tr_idx = ds.flat(ds.steps_ok(Kt), "train")
    ok_r = ds.steps_ok(KR)
    va_r = ds.flat(ok_r, "val")
    g = torch.Generator().manual_seed(1)
    va_r = va_r[torch.randperm(len(va_r), generator=g)]
    ep_t_v = ds.frame("ep_t", va_r)
    # noisy windows: some noise in the KR steps (frame-level flags, via a cumulative count)
    nz = ds.extra["noisy"].int()
    nz_cum = torch.cat([torch.zeros(1, ds.N, dtype=torch.int32), nz.cumsum(0, dtype=torch.int32)])
    tv, nv = va_r // ds.N, va_r % ds.N
    n_noisy = nz_cum[(tv + KR).clamp_max(ds.T), nv] - nz_cum[tv, nv]
    sets = {"all": va_r[:a.eval_windows], "handoff": va_r[ep_t_v < H][:a.eval_windows],
            "clean": va_r[n_noisy == 0][:a.eval_windows], "noisy": va_r[n_noisy > 0][:a.eval_windows]}
    va1 = ds.flat(ds.steps_ok(1), "val")
    va1 = va1[torch.randperm(len(va1), generator=g)[:50000]]
    st = {k: v.to(dev) for k, v in ds.norm_stats(seed=a.seed).items()}
    sa_mean, sa_std, c_mean, c_std, d_mean, d_std = (st[k] for k in ("sa_mean", "sa_std", "ctx_mean", "ctx_std",
                                                                       "delta_mean", "delta_std"))
    bounds = ds.bounds
    q_sl = slice(int(bounds[1]), int(bounds[2]))
    info = {"frames": ds.T * ds.N, "episodes": ds.E, "train_windows": len(tr_idx), "val_rollout_windows": len(va_r),
            "val_sets": {k: len(v) for k, v in sets.items()}, "reset_check": ds.reset_check,
            "noisy_frac": float(ds.extra["noisy"].float().mean()), "load_min": (time.time() - t0) / 60}
    print(f"[dyn_m4] {json.dumps(info)}", flush=True)
    in_dim = H * (S + A) + C
    model = DynamicsModel(in_dim, S, list(a.hidden), a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    cfg = OmegaConf.create({"wandb": {"project": "ladderman", "entity": None, "group": "safety_methods",
                                      "mode": a.wandb_mode, "tags": ["safety_methods", "simdist"]}, "args": vars(a)})
    run = init_wandb(cfg, a.out, a.name or f"dynamics_m4_k{a.multistep_k}", OmegaConf.to_container(cfg))
    run.summary.update({f"data/{k}": v for k, v in info.items() if not isinstance(v, dict)})

    def step_model(win, ctx_n):
        """win [B, H, S + A] raw -> s_{t+1} [B, S] (the last state + the predicted delta, quaternion renormalized)."""
        x = torch.cat([((win - sa_mean) / sa_std).flatten(1), ctx_n], -1)
        d = model(x) * d_std + d_mean
        s = win[:, -1, :S] + d
        q = s[:, q_sl]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = torch.where(q[:, :1] < 0, -q, q)
        return torch.cat([s[:, :q_sl.start], q, s[:, q_sl.stop:]], -1)

    def rollout(i, K):
        """Open-loop K steps from frames i with the recorded actions -> predicted [B, K, S], true [B, K, S]."""
        w = ds.gather(i, range(-H + 1, K + 1)).to(dev, non_blocking=True)    # frames t-H+1 .. t+K
        ctx_n = (ds.ctx_of(i).to(dev) - c_mean) / c_std
        buf = w.clone()
        preds = []
        for k in range(K):
            s_next = step_model(buf[:, k:k + H], ctx_n)
            preds.append(s_next)
            buf = torch.cat([buf[:, :k + H], torch.cat([s_next, w[:, k + H, S:]], -1)[:, None], buf[:, k + H + 1:]], 1)
        return torch.stack(preds, 1), w[:, H:, :S]

    kscale = torch.arange(1, Kt + 1, device=dev, dtype=torch.float32)[None, :, None]

    def loss_fn(i):
        pred, true = rollout(i, Kt)
        return (((pred - true) / (d_std * kscale)) ** 2).mean()

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        # 1-step
        pe = []
        for c in va1.split(8192):
            p, tr = rollout(c, 1)
            pe.append(p[:, 0] - tr[:, 0])
        e = torch.cat(pe)
        out["val_mse_norm"] = float(((e / d_std) ** 2).mean())
        for k, lo, hi in zip(STATE_PARTS, bounds[:-1], bounds[1:]):
            out[f"val_rmse/{k}"] = float(e[:, lo:hi].pow(2).mean().sqrt())
        for name, idx in sets.items():
            if len(idx) == 0:
                continue
            es = []
            for c in idx.split(4096):
                p, tr = rollout(c, KR)
                es.append(p[:, -1] - tr[:, -1])
            e = torch.cat(es)
            out[f"rollout{KR}_{name}/norm"] = float(((e / sa_std[:S]) ** 2).mean())
            for k, lo, hi in zip(STATE_PARTS, bounds[:-1], bounds[1:]):
                out[f"rollout{KR}_{name}/{k}"] = float(e[:, lo:hi].pow(2).mean().sqrt())
        model.train()
        return out

    best, ev = float("inf"), {}
    gen = torch.Generator().manual_seed(a.seed)
    for step in range(1, a.steps + 1):
        i = tr_idx[torch.randint(len(tr_idx), (a.batch,), generator=gen)]
        loss = loss_fn(i)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            run.log({"dynamics/train_loss": loss.item(), "dynamics/lr": sched.get_last_lr()[0], "step": step})
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate()
            run.log({f"dynamics/{k}": v for k, v in ev.items()} | {"step": step})
            print(f"[dyn_m4] step {step} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min): " +
                  " ".join(f"{k}={v:.4g}" for k, v in ev.items()), flush=True)
            score = ev[f"rollout{KR}_all/norm"]
            if score < best:
                best = score
                atomic_save({"model": model.state_dict(), "in_dim": in_dim, "state_dim": S, "hidden": list(a.hidden),
                             "dropout": a.dropout, "history": H, "state_parts": STATE_PARTS, "state_sizes": ds.sizes,
                             **{k: v.cpu() for k, v in st.items()}, "val": ev, "step": step, "dataset_dir": a.data,
                             "multistep_k": a.multistep_k, "ladder_context": "initial",
                             "note": "input [s,a] x history (oldest first) + the episode's initial ladder context; "
                                     "output normalized s_{t+1}-s_t (M4 SimDist dataset)"},
                            os.path.join(a.out, "dynamics.pt"))
    with open(os.path.join(a.out, "dynamics_metrics.json"), "w") as f:
        json.dump({"data": info, "val_last": ev, f"best_rollout{KR}_all_norm": best, "args": vars(a)}, f, indent=1)
    run.summary.update({f"dynamics/final_{k}": v for k, v in ev.items()})
    run.finish()
    print(f"[dyn_m4] done ({(time.time() - t0) / 60:.1f} min), best rollout{KR}_all/norm {best:.4g}", flush=True)


if __name__ == "__main__":
    main()
