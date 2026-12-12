"""Offline lambda-reachability safety value V(x) for the ladder expert under perturbations (no simulator).

    CUDA_VISIBLE_DEVICES=1 python scripts/lambda_reach/train_value.py \
        --data outputs/safefall_v4_500/push outputs/safefall_v4_500/slip outputs/safefall_v4_500/push_slip \
        --out outputs/lambda_reach_value/incl57.0_sp0.25

Data: record_failures.py rollouts of the expert (active_adaptation/lambda_reach/data.py for features / segments),
margin l = safety_margin (l > 0 = failure). Trainer: lambda_reach's LambdaReachabilityTrainer (vectorized port,
active_adaptation/lambda_reach/trainer.py) with its pipeline defaults. Rollouts are split 90/10 into train / test.

Test metrics (lambda_reach's, against the Monte-Carlo value V_mc = future max of l in the segment):
    value_mse, inv_acc (sign(V <= 0) == (V_mc <= 0)), per state category
and as a fall warning on the expert's test rollouts (after the perturbation):
    detect_rate (V > 0 at some frame before the fall), lead time (fall frame - first V > 0 frame),
    false_alarm (non-falling rollouts with V > 0 at some frame after the perturbation).
Outputs: <out>/value.pt (critics + feature normalization), metrics.json, train_log.jsonl, test_values.npz.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from active_adaptation.lambda_reach.data import CATEGORIES, future_max, load  # noqa: E402
from active_adaptation.lambda_reach.trainer import LambdaReachConfig, LambdaReachTrainer  # noqa: E402


@torch.no_grad()
def evaluate(tr, data, rollouts, dt, chunk=64):
    V = torch.cat([tr.value(data.x[rollouts[i:i + chunk]]) for i in range(0, len(rollouts), chunk)])  # [R', T]
    l, seg = data.l[rollouts], data.seg_end[rollouts]
    vmc = future_max(l, seg)
    cat = data.category[rollouts]
    m = {"value_mse": ((V - vmc) ** 2).mean().item(), "inv_acc": ((V <= 0) == (vmc <= 0)).float().mean().item()}
    for i, c in enumerate(CATEGORIES):
        s = cat == i
        if s.any():
            m[f"{c}/value_mse"] = ((V - vmc)[s] ** 2).mean().item()
            m[f"{c}/inv_acc"] = ((V <= 0) == (vmc <= 0))[s].float().mean().item()
    # fall warning after the perturbation
    T = l.shape[1]
    t = torch.arange(T, device=l.device)[None]
    first, fell, ff = data.first[rollouts], data.fell[rollouts], data.fall_frame[rollouts]
    after = (first[:, None] >= 0) & (t >= first[:, None])
    alarm = (V > 0) & after
    a_first = torch.where(alarm.any(1), alarm.float().argmax(1), torch.full_like(first, -1))
    fallen = fell & (ff >= 0) & (first >= 0)
    det = fallen & (a_first >= 0) & (a_first < ff)
    lead = ((ff - a_first) * dt)[det]
    ok = ~fell & (first >= 0)
    m.update({"fall_rollouts": int(fallen.sum()), "detect_rate": det.sum().item() / max(int(fallen.sum()), 1),
              "lead_s_median": lead.median().item() if len(lead) else float("nan"),
              "lead_s_p10": lead.quantile(0.1).item() if len(lead) else float("nan"),
              "ok_rollouts": int(ok.sum()), "false_alarm": (alarm.any(1) & ok).sum().item() / max(int(ok.sum()), 1)})
    for i, md in enumerate(data.modes):
        s = data.mode[rollouts] == i
        if (fallen & s).any():
            m[f"{md}/detect_rate"] = (det & s).sum().item() / int((fallen & s).sum())
        if (ok & s).any():
            m[f"{md}/false_alarm"] = (alarm.any(1) & ok & s).sum().item() / int((ok & s).sum())
    return m, V, vmc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--test_frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt", type=float, default=0.02)
    for k, v in LambdaReachConfig().__dict__.items():
        if k not in ("batch_size", "hidden_dims"):
            p.add_argument(f"--{k}", type=type(v), default=v)
    p.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256])
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    cfg = LambdaReachConfig(**{k: getattr(a, k) for k in LambdaReachConfig().__dict__ if k not in ("batch_size",)})
    cfg.hidden_dims, cfg.batch_size = tuple(a.hidden_dims), a.batch

    t0 = time.time()
    data = load(a.data, dev)
    R, T, D = data.x.shape
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    perm = torch.randperm(R, generator=g).to(dev)
    perm = perm[data.valid[perm]]
    n_test = int(round(len(perm) * a.test_frac))
    test, train = perm[:n_test].sort().values, perm[n_test:].sort().values
    # train samples: frames with a successor in their segment
    tt = torch.arange(T, device=dev)[None].expand(len(train), T)
    ok = tt < data.seg_end[train]
    samp_r = train[:, None].expand(-1, T)[ok]
    samp_t = tt[ok]
    print(f"[lambda_reach] {R} rollouts x {T} frames, {D} features, train {len(train)} rollouts ({len(samp_r)} samples), "
          f"test {len(test)}, loaded in {time.time() - t0:.0f}s, device {dev}")

    tr = LambdaReachTrainer(D, cfg, dev)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    m0, _, _ = evaluate(tr, data, test, a.dt)
    print("[lambda_reach] step 0 test", json.dumps({k: round(v, 4) for k, v in m0.items()}))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        i = torch.randint(len(samp_r), (a.batch,), device=dev, generator=gen)
        info = tr.train_step(data, samp_r[i], samp_t[i], gen)
        if step % a.eval_every == 0 or step == a.steps:
            m, V, vmc = evaluate(tr, data, test, a.dt)
            row = {"step": step, "wall_s": time.time() - t0, **{f"train/{k}": v for k, v in info.items()},
                   **{f"test/{k}": v for k, v in m.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"[lambda_reach] step {step} loss {info['loss']:.4f} main {info['main']:.4f} | test mse "
                  f"{m['value_mse']:.4f} inv_acc {m['inv_acc']:.4f} detect {m['detect_rate']:.3f} "
                  f"lead {m['lead_s_median']:.2f}s false_alarm {m['false_alarm']:.3f}")
            sys.stdout.flush()
    torch.save({**tr.state_dict(), "x_mean": data.x_mean, "x_std": data.x_std, "data": a.data,
                "test_rollouts": test.cpu(), "args": vars(a)}, os.path.join(a.out, "value.pt"))
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump({"test": m, "args": vars(a), "rollouts": R, "train_rollouts": len(train), "test_rollouts": len(test)},
                  f, indent=2)
    np.savez_compressed(os.path.join(a.out, "test_values.npz"), rollouts=test.cpu().numpy(), V=V.cpu().numpy(),
                        V_mc=vmc.cpu().numpy(), l=data.l[test].cpu().numpy(), first=data.first[test].cpu().numpy(),
                        fall_frame=data.fall_frame[test].cpu().numpy(), fell=data.fell[test].cpu().numpy(),
                        mode=data.mode[test].cpu().numpy(), modes=np.array(data.modes))
    print("[lambda_reach] final test", json.dumps({k: round(v, 4) for k, v in m.items()}))


if __name__ == "__main__":
    main()
