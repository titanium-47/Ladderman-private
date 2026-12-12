"""Train the SafeFall fall predictor (GRU, 64 hidden units) on perturbed-expert rollouts.

Data: failures*.npz written by scripts/record_failures.py (keep_all=true, ideally lite=true over many batches).
Every rollout is used, whether it fell or not; spawn-ejected rollouts are dropped.

Labels (SafeFall Sec. IV-A), with time measured from the fall onset t0 (the first perturbation, or for a
spontaneous fall impact - 1.5 s) to the ground impact t_imp (T = t_imp - t0):
    safe       t <= t0 + 2T/3                     (and every frame of a rollout that did not fall)
    falling    t_imp - 100 ms <= t <= t_imp + 0.5 s
    ambiguous  in between (masked out of the loss); frames more than 0.5 s after the impact are masked too.
Loss: binary NLL on the unmasked frames (Adam, lr 1e-3, weight decay 1e-4, as in the paper).

Training samples are random crops of crop_s seconds with a zero initial hidden state and burn_in_s seconds of
unsupervised warm-up, so the predictor does not depend on how long it has been running. Half the crops of falling
rollouts end near the impact. Validation runs the GRU over whole rollouts, the way it is deployed.

Threshold: the smallest P(fall) threshold with a per-rollout false-alarm rate <= target_far on validation.
A false alarm is a flag on a rollout that does not fall, or a flag before t0 on one that does. Reported: the
detection rate (falls flagged before the impact) and the lead time (t_imp - first flag).

    python scripts/safefall/train_predictor.py --data outputs/safefall_big/incl57.0_sp0.25 \
        --out outputs/safefall_big/incl57.0_sp0.25/predictor.pt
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

SAFE, FALL, MASK = 0, 1, -1


def frame_labels(d):
    """Per-frame SAFE / FALL / MASK labels [N, T] of a failures npz (dict-like), plus fell, impact, t0, first.

    Shared with scripts/viser_fall_labels.py so the viewer shows exactly what the predictor is trained on.
    """
    dt = float(d["dt"])
    N, T = d["robot_root_pos"].shape[:2]
    push, slip = d["push_step"], d["slip_step"]
    first = np.where(push >= 0, np.where(slip >= 0, np.minimum(push, slip), push), slip)
    y = np.full((N, T), SAFE, np.int8)
    t = np.arange(T)[None]
    fell, imp = d["fell"].astype(bool), d["impact_step"].copy()
    imp = np.where(fell & (imp < 0), d["fall_step"], imp)  # no ground impact found: use the fall frame
    t0 = np.where(d["fell_before_perturb"] | (first < 0), np.maximum(imp - int(1.5 / dt), 0), first)
    Tr = imp - t0
    fl = fell[:, None]
    y[fl & (t > (t0 + 2 * Tr / 3)[:, None])] = MASK
    y[fl & (t >= (imp - int(round(0.1 / dt)))[:, None])] = FALL
    y[fl & (t > (imp + int(round(0.5 / dt)))[:, None])] = MASK
    return y, fell, imp, t0, first


def load(paths):
    feats, labels, info = [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        dt = float(d["dt"])
        q = torch.as_tensor(d["robot_root_quat"].astype(np.float32))
        q = q / q.norm(dim=-1, keepdim=True)
        x = predictor_features(q, torch.as_tensor(d["root_ang_vel"].astype(np.float32)),
                               torch.as_tensor(d["robot_joint_pos"].astype(np.float32)),
                               torch.as_tensor(d["robot_joint_vel"].astype(np.float32)),
                               torch.as_tensor(d["default_joint_pos"].astype(np.float32)))
        T = x.shape[1]
        y, fell, imp, t0, first = frame_labels(d)
        keep = ~d["spawn_ejected"].astype(bool)
        feats.append(x[keep].half())
        labels.append(torch.as_tensor(y[keep]))
        info.append({"fell": fell[keep], "impact": np.where(fell, imp, -1)[keep], "t0": np.where(fell, t0, first)[keep],
                     "mode": d["perturb_mode"][keep]})
        print(f"[data] {os.path.basename(p)}: {int(keep.sum())} rollouts, {int(fell[keep].sum())} falls, T={T}")
    info = {k: np.concatenate([i[k] for i in info]) for k in info[0]}
    return torch.cat(feats), torch.cat(labels), info, dt


def sample_batch(X, Y, info_imp, idx, crop, gen, device):
    """Random crops [B, crop]; for falling rollouts, half the crops end within 1 s after the impact."""
    T = X.shape[1]
    B = len(idx)
    start = torch.randint(0, T - crop + 1, (B,), generator=gen)
    imp = torch.as_tensor(info_imp[idx])
    near = (imp >= 0) & (torch.rand(B, generator=gen) < 0.5)
    end = imp + torch.randint(0, 50, (B,), generator=gen)
    start = torch.where(near, (end - crop).clamp(0, T - crop), start)
    ar = start[:, None] + torch.arange(crop)[None]
    ii = torch.as_tensor(idx)[:, None]
    return X[ii, ar].float().to(device), Y[ii, ar].long().to(device)


@torch.no_grad()
def evaluate(model, X, Y, info, idx, device, dt, target_far):
    probs = []
    for k in range(0, len(idx), 1024):
        x = X[idx[k:k + 1024]].float().to(device)
        logit, _ = model(x)
        probs.append(torch.sigmoid(logit).cpu())
    P = torch.cat(probs).numpy()  # [n, T]
    y = Y[idx].numpy()
    m = y != MASK
    frame_acc = float(((P > 0.5) == (y == FALL))[m].mean())
    nll = float(F.binary_cross_entropy(torch.as_tensor(P[m]).clamp(1e-6, 1 - 1e-6), torch.as_tensor((y == FALL)[m]).float()))
    fell, imp, t0 = info["fell"][idx], info["impact"][idx], info["t0"][idx]
    T = P.shape[1]
    t = np.arange(T)[None]
    # false alarm region: whole rollout if no fall, else before the onset t0
    fa_region = np.where(fell[:, None], t < t0[:, None], True)
    det_region = fell[:, None] & (t < imp[:, None])  # flagged before the impact

    def stats(thr):
        flag = P > thr
        far = float((flag & fa_region).any(1).mean())
        det = (flag & det_region & (t >= t0[:, None])).any(1)
        first = np.where(det, np.argmax(flag & (t >= t0[:, None]), 1), -1)
        lead = (imp - first)[fell & det] * dt
        return far, float(det[fell].mean()) if fell.any() else 0.0, float(np.median(lead)) if len(lead) else 0.0

    thrs = 1.0 / (1.0 + np.exp(-np.linspace(-3.0, 9.0, 121)))  # 0.05 .. 0.9999, uniform in logit
    rows = [(thr, *stats(thr)) for thr in thrs]
    ok = [r for r in rows if r[1] <= target_far]
    best = min(ok, key=lambda r: r[0]) if ok else max(rows, key=lambda r: r[0])
    return {"frame_acc": frame_acc, "nll": nll, "threshold": float(best[0]), "false_alarm_rate": best[1],
            "detection_rate": best[2], "median_lead_time_s": best[3],
            "at_0.5": dict(zip(["false_alarm_rate", "detection_rate", "median_lead_time_s"], stats(0.5)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="npz files or directories of failures*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--crop_s", type=float, default=4.0)
    ap.add_argument("--burn_in_s", type=float, default=0.3)
    ap.add_argument("--iters_per_epoch", type=int, default=2000,
                    help="0 = one pass over the frames (n_train * T / (batch * crop)); too few updates for ~30k rollouts")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--target_far", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = []
    for p in args.data:
        paths += sorted(glob.glob(os.path.join(p, "failures*.npz"))) if os.path.isdir(p) else [p]
    X, Y, info, dt = load(paths)
    N, T, D = X.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(N, generator=gen).numpy()
    n_val = max(int(N * args.val_frac), 1)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"[data] {N} rollouts ({int(info['fell'].sum())} fell), {len(tr_idx)} train / {n_val} val, T={T}, D={D}, "
          f"frames safe/falling/masked = {(Y == SAFE).float().mean():.3f}/{(Y == FALL).float().mean():.3f}/"
          f"{(Y == MASK).float().mean():.3f}")

    model = FallPredictor(D).to(device)
    xs = X[tr_idx].float()
    model.feat_mean.copy_(xs.reshape(-1, D).mean(0).to(device))
    model.feat_std.copy_(xs.reshape(-1, D).std(0).clamp_min(1e-3).to(device))
    del xs
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    crop = min(int(round(args.crop_s / dt)), T)
    burn = int(round(args.burn_in_s / dt))
    iters = args.iters_per_epoch or max(int(len(tr_idx) * T / (args.batch * crop)), 50)
    # class balance: falling frames are rare; weight them so each class contributes equally
    m = Y[tr_idx] != MASK
    pos_frac = float((Y[tr_idx] == FALL)[m].float().mean())
    pos_weight = torch.tensor((1 - pos_frac) / max(pos_frac, 1e-6), device=device)
    print(f"[train] {args.epochs} epochs x {iters} iters, crop {crop} steps, burn-in {burn}, pos_weight {pos_weight:.1f}")
    t_start = time.time()
    hist = []
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for it in range(iters):
            bi = tr_idx[torch.randint(0, len(tr_idx), (args.batch,), generator=gen).numpy()]
            x, y = sample_batch(X, Y, info["impact"], bi, crop, gen, device)
            logit, _ = model(x)
            logit, y = logit[:, burn:], y[:, burn:]
            mk = y != MASK
            loss = F.binary_cross_entropy_with_logits(logit[mk], (y[mk] == FALL).float(), pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        model.eval()
        ev = evaluate(model, X, Y, info, val_idx, device, dt, args.target_far)
        hist.append({"epoch": ep, "train_loss": tot / iters, **ev})
        print(f"[epoch {ep}] loss {tot / iters:.4f} | val {json.dumps(ev)} | {time.time() - t_start:.0f}s")
        sys.stdout.flush()

    ev = hist[-1]
    model.threshold.fill_(ev["threshold"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": D, "hidden_dim": model.hidden_dim, "dt": dt,
                "threshold": ev["threshold"], "val": ev, "history": hist, "data": paths, "args": vars(args)}, args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump({"val": ev, "history": hist, "num_rollouts": int(N), "num_falls": int(info["fell"].sum())}, f, indent=2)
    print(f"saved {args.out} (threshold {ev['threshold']:.4f})")


if __name__ == "__main__":
    main()
