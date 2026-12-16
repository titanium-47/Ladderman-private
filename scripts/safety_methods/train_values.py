"""Supervised safety value functions on the pre-collected expert dataset (lambda_reach, arXiv 2606.16022).

    python scripts/safety_methods/train_values.py dataset_dir=<dir> out_dir=<dir>

Margin l(s) = ground_contact_margin (+1 = a non-foot link on the ground, -1 otherwise); V(s) > 0 predicts that the
expert's trajectory from s reaches the ground. As in lambda_reach, trajectories are split at every event (here: every
push, and the episode end), and a state only looks ahead to the end of its segment.

  lambda  lambda-reachability (LambdaReachTrainer, port on branch lambda-reach-value): truncated-geometric horizon,
          max-over-prefix targets bootstrapped from twin Polyak target critics, stochastic absorption, lower-bound /
          monotonicity hinges, sign BCE. The paper's defaults (lambda = delta = 0.99, tau = 0.005, lr 1e-3).
  sv      the paper's supervised baseline: MSE regression of the Monte-Carlo label max_{k >= t} l(s_k) in the segment.

Inputs: the non-reference observation columns (policy, object, priv; obs_layout.RefMasker) as the expert's VecNorm
normalizes them, z-normalized again with train-split statistics. Batches are class-balanced (half invariant, half not:
lambda_reach downsamples the majority class). 90 / 10 train / val split by env column.
Outputs: out_dir/value_{lambda,sv}.pt (+ x_mean / x_std / groups), metrics.json.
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

from active_adaptation.lambda_reach.trainer import LambdaReachConfig, LambdaReachTrainer, build_mlp, init_value_head_negative  # noqa: E402
from active_adaptation.safety_methods.data import SafetyDataset  # noqa: E402
from scripts.safety_methods.common import abspath, atomic_save, init_wandb  # noqa: E402


def future_max(l: torch.Tensor, seg_end: torch.Tensor) -> torch.Tensor:
    """[R, T] max_{t <= k <= seg_end[r, t]} l[r, k] (segments are contiguous runs ending at seg_end)."""
    R, T = l.shape
    out = torch.empty_like(l)
    acc = l[:, T - 1].clone()
    out[:, T - 1] = acc
    for t in range(T - 2, -1, -1):
        same = seg_end[:, t] == seg_end[:, t + 1]
        acc = torch.where(same, torch.maximum(l[:, t], acc), l[:, t])
        out[:, t] = acc
    return out


class Data:
    """[R, T] views (R = env columns, T = time) as LambdaReachTrainer expects: x, l, seg_end."""

    def __init__(self, x, l, seg_end):
        self.x, self.l, self.seg_end = x, l, seg_end


class BalancedSampler:
    def __init__(self, valid: torch.Tensor, label_pos: torch.Tensor, rows: torch.Tensor, gen):
        m = valid.clone()
        m[~torch.isin(torch.arange(valid.shape[0], device=valid.device), rows)] = False
        self.pos = (m & label_pos).nonzero()
        self.neg = (m & ~label_pos).nonzero()
        self.gen = gen

    def sample(self, B):
        hp = B // 2 if len(self.pos) else 0
        a = self.pos[torch.randint(len(self.pos), (hp,), device=self.pos.device, generator=self.gen)] if hp else self.pos[:0]
        b = self.neg[torch.randint(len(self.neg), (B - hp,), device=self.neg.device, generator=self.gen)]
        rt = torch.cat([a, b])
        return rt[:, 0], rt[:, 1]


@torch.no_grad()
def evaluate(value_fn, data, mc, valid, rows, term_contact, l, chunk=200):
    """Val metrics: MSE / invariant accuracy vs the MC label; fall warning on the episodes of the val columns."""
    v = torch.cat([value_fn(data.x[rows, s:s + chunk].reshape(-1, data.x.shape[-1])).reshape(len(rows), -1)
                   for s in range(0, data.x.shape[1], chunk)], 1)
    m = valid[rows]
    y = mc[rows]
    out = {"mse": float(((v - y)[m] ** 2).mean()), "invariant_acc": float(((v <= 0) == (y <= 0))[m].float().mean()),
           "unsafe_recall": float((v[m & (y > 0)] > 0).float().mean()) if (m & (y > 0)).any() else float("nan"),
           "safe_recall": float((v[m & (y <= 0)] <= 0).float().mean()) if (m & (y <= 0)).any() else float("nan"),
           "frac_unsafe": float((y[m] > 0).float().mean())}
    # warning lead time: for frames before the first ground contact of a segment that reaches the ground,
    # how many steps before contact V first went > 0 (within the segment)
    lr, lead, false_alarm = l[rows], [], []
    for i in range(len(rows)):
        vv, yy, mm, ll = v[i].cpu().numpy(), y[i].cpu().numpy(), m[i].cpu().numpy(), lr[i].cpu().numpy()
        contact = np.nonzero((ll > 0) & mm)[0]
        if len(contact):
            c = contact[0]
            pre = np.nonzero((vv[:c] > 0) & mm[:c] & (yy[:c] > 0))[0]
            # consecutive warning run ending at c
            k = c - 1
            while k >= 0 and mm[k] and vv[k] > 0 and yy[k] > 0:
                k -= 1
            lead.append(c - 1 - k)
        safe = mm & (yy <= 0)
        if safe.any():
            false_alarm.append(float((vv[safe] > 0).mean()))
    out["lead_steps_median"] = float(np.median(lead)) if lead else float("nan")
    out["false_alarm_rate"] = float(np.mean(false_alarm)) if false_alarm else float("nan")
    return out


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_values", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    ds = SafetyDataset(abspath(cfg.dataset_dir))
    groups = list(cfg.groups)
    t0 = time.time()
    # [T, N] -> [R = N, T] for the trainer
    x = torch.from_numpy(ds.noref_obs(groups, dtype=np.float32)).transpose(0, 1).contiguous()
    l = torch.from_numpy(np.asarray(ds.arr("margin"))).T.contiguous().float()
    seg_end = torch.from_numpy(ds.segment_end(split_at_push=bool(cfg.split_at_push))).T.contiguous()
    ep_t = torch.from_numpy(np.asarray(ds.arr("ep_t"))).T.contiguous()
    term = torch.from_numpy(np.asarray(ds.arr("terminated"))).T.contiguous()
    R, T, D = x.shape
    print(f"[values] {R} envs x {T} steps, D = {D}, loaded in {time.time() - t0:.0f}s", flush=True)
    perm = torch.randperm(R, generator=torch.Generator().manual_seed(int(cfg.seed)))
    n_val = max(1, int(round(R * float(cfg.val_frac))))
    val_rows, train_rows = perm[:n_val].sort().values, perm[n_val:].sort().values
    valid = (ep_t > 0)
    mean = x[train_rows][valid[train_rows]].mean(0)
    std = x[train_rows][valid[train_rows]].std(0).clamp_min(1e-3)
    x = ((x - mean) / std).clamp(-float(cfg.clip_x), float(cfg.clip_x))
    seg_end = seg_end.to(dev)
    tt = torch.arange(T)[None].expand(R, T)
    samplable = valid & (tt < seg_end.cpu())                    # at least one successor in the segment
    mc = future_max(l, seg_end.cpu())
    x, l, mc, valid_d, samplable = x.to(dev), l.to(dev), mc.to(dev), valid.to(dev), samplable.to(dev)
    data = Data(x, l, seg_end)
    run = init_wandb(cfg, out_dir, cfg.wandb.name or f"values_{cfg.run_name}", OmegaConf.to_container(cfg))
    info = {"R": R, "T": T, "D": D, "frac_unsafe_frames": float((mc[valid_d] > 0).float().mean()),
            "frac_on_ground": float((l[valid_d] > 0).float().mean())}
    print(f"[values] {info}", flush=True)
    run.summary.update({f"data/{k}": v for k, v in info.items()})
    sampler = BalancedSampler(samplable, mc > 0, train_rows.to(dev), gen)
    meta = {"groups": groups, "x_mean": mean, "x_std": std, "clip_x": float(cfg.clip_x), "split_at_push": bool(cfg.split_at_push),
            "dataset_dir": abspath(cfg.dataset_dir), "convention": "V > 0: the expert reaches the ground (l > 0) from s",
            "val_rows": val_rows}
    results = {"data": info}

    for method in cfg.methods:
        steps, B = int(cfg[method].steps), int(cfg[method].batch_size)
        if method == "lambda":
            lc = LambdaReachConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in
                                      OmegaConf.to_container(cfg.lambda_cfg).items()})
            tr = LambdaReachTrainer(D, lc, dev)
            value_fn = tr.value
            step_fn = lambda r, t: tr.train_step(data, r, t, gen)  # noqa: E731
            state = lambda: tr.state_dict()  # noqa: E731
        elif method == "sv":
            net = build_mlp(D, tuple(cfg.sv.hidden_dims)).to(dev)
            init_value_head_negative(net, float(cfg.sv.head_bias))
            opt = torch.optim.Adam(net.parameters(), lr=float(cfg.sv.lr))
            value_fn = lambda z: net(z).squeeze(-1)  # noqa: E731

            def step_fn(r, t, net=net, opt=opt):
                loss = ((net(x[r, t]).squeeze(-1) - mc[r, t]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                return {"loss": loss.item()}
            state = lambda net=net: {"net": net.state_dict(), "hidden_dims": list(cfg.sv.hidden_dims)}  # noqa: E731
        else:
            raise ValueError(method)
        print(f"[values] training {method}: {steps} steps x {B}", flush=True)
        best = None
        for s in range(1, steps + 1):
            r, t = sampler.sample(B)
            logs = step_fn(r, t)
            if s % int(cfg.log_every) == 0:
                run.log({f"{method}/{k}": v for k, v in logs.items()} | {"step": s})
            if s % int(cfg.eval_every) == 0 or s == steps:
                ev = evaluate(value_fn, data, mc, valid_d, val_rows.to(dev), term, l)
                run.log({f"{method}/val_{k}": v for k, v in ev.items()} | {"step": s})
                print(f"[values] {method} step {s}: " + " ".join(f"{k}={v:.4g}" for k, v in ev.items()), flush=True)
                best = ev
                atomic_save({"method": method, **meta, **state(), "val": ev, "step": s},
                            os.path.join(out_dir, f"value_{method}.pt"))
        results[method] = best
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(results, f, indent=1)
    run.summary.update({f"{m}/final_{k}": v for m in cfg.methods for k, v in (results[m] or {}).items()})
    run.finish()
    print("[values] done " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
