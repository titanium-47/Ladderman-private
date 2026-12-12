"""Train a GRU classifier of post-perturbation vs pre-perturbation states (balanced 50 / 50 sampling).

Data: failures*.npz from scripts/record_failures.py (keep_all=true lite=true), recorded with push_slip only:

    python scripts/record_failures.py keep_all=true lite=true num_batches=4 task.num_envs=4096 perturb.none_frac=0.1 \
        "perturb.modes=[push_slip]" "perturb.push_speed=[1.0,2.0]" perturb.push_slip_max_gap_s=0.0 \
        perturb.slip_friction=0.01 perturb.slip_friction_s=0.4 out_dir=outputs/safefall_pushslip/incl57.0_sp0.25
    python scripts/safefall/train_perturb_classifier.py --data outputs/safefall_pushslip/incl57.0_sp0.25 \
        --out outputs/safefall_pushslip/incl57.0_sp0.25/perturb_classifier.pt

Label of frame t of a rollout perturbed at step p (push and slip on the same step; the perturbation is applied
before the action of frame p, so its effect first shows in frame p):
    positive (post-perturbation)  t >= p        (optionally only t < p + post_s / dt, --post_s)
    negative (pre-perturbation)   t <  p
Unperturbed rollouts (perturb.none_frac, mode "none") are all negative. Every rollout is used, whether it fell or
not. Dropped: spawn-ejected rollouts, rollouts that fell before their perturbation or without one (their
pre-perturbation frames are not nominal), and perturbed-mode rollouts whose perturbation was never applied.

Balanced sampling: each training sample is one target frame, a positive with probability 0.5 and a negative
otherwise, drawn uniformly over the positive / negative frames of a uniformly drawn rollout (only perturbed
rollouts for positives, any rollout for negatives). The GRU (same model and inputs as the SafeFall fall predictor, active_adaptation/safefall/predictor.py) runs from a zero hidden
state over the hist_s seconds of history that end at the target frame, and the loss (binary NLL) is on the
target frame only, so every batch is exactly 50 / 50.

Validation runs the GRU over whole held-out rollouts, as deployed. Reported: the balanced accuracy at 0.5 (mean of
the post- and pre-perturbation frame accuracies), the per-rollout false-alarm rate (any flag before p), the
detection latency (first flag at/after p, minus p) and, for rollouts that fell, the lead time before the ground
impact; at 0.5 and at the threshold with <= target_far false alarms. The checkpoint has the FallPredictor format
(FallPredictor.load works), with threshold = the target_far threshold.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from active_adaptation.safefall.predictor import FallPredictor, predictor_features  # noqa: E402


def load(paths):
    feats, info = [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        dt = float(d["dt"])
        q = torch.as_tensor(d["robot_root_quat"].astype(np.float32))
        x = predictor_features(q / q.norm(dim=-1, keepdim=True), torch.as_tensor(d["root_ang_vel"].astype(np.float32)),
                               torch.as_tensor(d["robot_joint_pos"].astype(np.float32)),
                               torch.as_tensor(d["robot_joint_vel"].astype(np.float32)),
                               torch.as_tensor(d["default_joint_pos"].astype(np.float32)))
        push, slip = d["push_step"], d["slip_step"]
        first = np.where(push >= 0, np.where(slip >= 0, np.minimum(push, slip), push), slip)
        T = x.shape[1]
        modes = [str(m) for m in d["modes"]]
        unpert = d["perturb_mode"] == modes.index("none") if "none" in modes else np.zeros(len(first), bool)
        keep = ~d["spawn_ejected"].astype(bool) & ~d["fell_before_perturb"].astype(bool) & ((first >= 1) | unpert)
        fell = d["fell"].astype(bool)
        imp = np.where(fell & (d["impact_step"] < 0), d["fall_step"], d["impact_step"])
        feats.append(x[keep].half())
        info.append({"p": np.where(unpert, T, first)[keep],  # unperturbed: every frame is pre-perturbation
                     "fell": fell[keep], "impact": np.where(fell, imp, -1)[keep], "unperturbed": unpert[keep],
                     "gap": np.where((push >= 0) & (slip >= 0), slip - push, -1)[keep]})
        print(f"[data] {os.path.basename(p)}: kept {int(keep.sum())}/{len(keep)} rollouts "
              f"({int(unpert[keep].sum())} unperturbed; dropped {int((unpert & ~keep).sum())} unperturbed that fell or "
              f"were spawn-ejected), "
              f"{int(fell[keep].sum())} fell, push-slip gap steps {np.unique(info[-1]['gap'])[:5]}")
    info = {k: np.concatenate([i[k] for i in info]) for k in info[0]}
    return torch.cat(feats), info, dt


def sample_batch(X, p, pert_idx, all_idx, B, crop, post, gen, device):
    """B target frames (50% post, 50% pre perturbation) and the crop of history ending at each.

    Positives come from a uniformly drawn perturbed rollout, negatives from any rollout (perturbed or not).
    """
    T = X.shape[1]
    pos = torch.rand(B, generator=gen) < 0.5
    ip = torch.as_tensor(pert_idx)[torch.randint(0, len(pert_idx), (B,), generator=gen)]
    ia = torch.as_tensor(all_idx)[torch.randint(0, len(all_idx), (B,), generator=gen)]
    idx = torch.where(pos, ip, ia).numpy()
    pp = torch.as_tensor(p[idx])
    hi = (pp + post).clamp(max=T) if post else torch.full_like(pp, T)  # positives in [p, hi), negatives in [0, p)
    u = torch.rand(B, generator=gen)
    tgt = torch.where(pos, pp + (u * (hi - pp)).long().clamp(max=(hi - pp) - 1), (u * pp).long().clamp(max=pp - 1))
    start = (tgt - crop + 1).clamp(min=0).clamp(max=T - crop)
    ar = start[:, None] + torch.arange(crop)[None]
    x = X[torch.as_tensor(idx)[:, None], ar].float().to(device)
    return x, (tgt - start).to(device), pos.float().to(device)


@torch.no_grad()
def evaluate(model, X, info, idx, device, dt, target_far, post):
    P = []
    for k in range(0, len(idx), 1024):
        P.append(torch.sigmoid(model(X[idx[k:k + 1024]].float().to(device))[0]).cpu())
    P = torch.cat(P).numpy()
    T = P.shape[1]
    t = np.arange(T)[None]
    p, fell, imp = info["p"][idx][:, None], info["fell"][idx], info["impact"][idx]
    un = info["unperturbed"][idx]
    pre = t < p
    postm = (t >= p) & ((t < p + post) if post else True)

    def stats(thr):
        flag = P > thr
        far = float((flag & pre).any(1).mean())
        after = flag & (t >= p)
        det = after.any(1) & ~un
        first = np.where(det, after.argmax(1), -1)
        lat = (first - p[:, 0])[det] * dt
        fd = fell & det
        lead = (imp - first)[fd] * dt
        bins = {}
        for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 1.0), (1.0, 99)]:
            m = postm & (t >= p + lo / dt) & (t < p + hi / dt)
            bins[f"{lo}-{hi}s"] = round(float(flag[m].mean()), 3) if m.any() else None
        return {"threshold": float(thr), "false_alarm_rate": far, "detection_rate": float(det[~un].mean()),
                "false_alarm_rate_unperturbed": float(flag[un].any(1).mean()) if un.any() else None,
                "false_alarm_rate_perturbed_pre": float((flag & pre)[~un].any(1).mean()),
                "latency_s": np.percentile(lat, [10, 50, 90]).round(3).tolist() if len(lat) else None,
                "lead_before_impact_s": np.percentile(lead, [10, 50, 90]).round(3).tolist() if len(lead) else None,
                "flagged_frac_by_time_since_perturb": bins,
                "balanced_acc": 0.5 * (float(flag[postm].mean()) + float((~flag[pre]).mean()))}

    thrs = 1.0 / (1.0 + np.exp(-np.linspace(-3.0, 9.0, 121)))
    far = np.array([float(((P > th) & pre).any(1).mean()) for th in thrs])
    ok = np.nonzero(far <= target_far)[0]
    thr = thrs[ok[0]] if len(ok) else thrs[-1]
    return {"at_0.5": stats(0.5), "at_target_far": stats(thr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="npz files or directories of failures*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hist_s", type=float, default=2.0, help="history the GRU sees before the target frame")
    ap.add_argument("--post_s", type=float, default=0.0, help="> 0: positives only up to this long after the perturbation")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--target_far", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = []
    for p in args.data:
        paths += sorted(glob.glob(os.path.join(p, "failures*.npz"))) if os.path.isdir(p) else [p]
    X, info, dt = load(paths)
    N, T, D = X.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(N, generator=gen).numpy()
    n_val = max(int(N * args.val_frac), 1)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_pert = tr_idx[~info["unperturbed"][tr_idx]]
    post = int(round(args.post_s / dt)) if args.post_s > 0 else 0
    crop = min(int(round(args.hist_s / dt)) + 1, T)
    print(f"[data] {N} rollouts ({int(info['fell'].sum())} fell), {len(tr_idx)} train / {n_val} val, T={T}, D={D}, "
          f"perturbation at {np.percentile(info['p'] * dt, [0, 50, 100]).round(2)} s, crop {crop} steps")

    model = FallPredictor(D).to(device)
    xs = X[tr_idx].float().reshape(-1, D)
    model.feat_mean.copy_(xs.mean(0).to(device))
    model.feat_std.copy_(xs.std(0).clamp_min(1e-3).to(device))
    del xs
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t_start, hist, tot, npos = time.time(), [], 0.0, 0.0
    for it in range(1, args.iters + 1):
        model.train()
        x, k, y = sample_batch(X, info["p"], tr_pert, tr_idx, args.batch, crop, post, gen, device)
        logit, _ = model(x)
        logit = logit.gather(1, k[:, None])[:, 0]
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
        npos += y.mean().item()
        if it % args.eval_every == 0 or it == args.iters:
            model.eval()
            ev = evaluate(model, X, info, val_idx, device, dt, args.target_far, post)
            n = args.eval_every if it % args.eval_every == 0 else it % args.eval_every
            hist.append({"iter": it, "train_loss": tot / n, "train_pos_frac": npos / n, **ev})
            print(f"[iter {it}] loss {tot / n:.4f} pos_frac {npos / n:.3f} | {json.dumps(ev)} | {time.time() - t_start:.0f}s")
            sys.stdout.flush()
            tot, npos = 0.0, 0.0

    ev = hist[-1]
    thr = ev["at_target_far"]["threshold"]
    model.threshold.fill_(thr)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": D, "hidden_dim": model.hidden_dim, "dt": dt,
                "threshold": thr, "val": ev, "history": hist, "data": paths, "args": vars(args),
                "kind": "post_vs_pre_perturbation"}, args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump({"val": ev, "history": hist, "num_rollouts": int(N), "num_falls": int(info["fell"].sum())}, f, indent=2)
    print(f"saved {args.out} (threshold {thr:.4f})")


if __name__ == "__main__":
    main()
