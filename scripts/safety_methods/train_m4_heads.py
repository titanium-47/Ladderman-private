"""Heads on the dynamics model's state space for MPPI on M4 (simdist.md, "M4 SimDist model").

    python scripts/safety_methods/train_m4_heads.py --data <m4 dataset> --dynamics <dynamics.pt> --out <heads.pt>

Data: the M4 SimDist dataset (collect_m4_dataset.py, model_data.py), the same 90 / 10 env-column split (seed 0) as
train_dynamics_m4.py. Input: state-history features (model_shield.head_features: s_{i-4..i}, a_{i-5..i-1}, the episode's
initial ladder context, the dynamics model's normalization); history before the episode's reset comes from the
expert's pre-reset frames.

    v_mc  the M4 safety value: MSE on the Monte-Carlo label max_{k >= t} margin(s_k) over the frame's segment, class-
          balanced batches (train_values.py `sv`). Segments end at every push, at every noise-burst onset and at the
          episode end, so the label is the outcome of M4 itself (no noise) up to the next event. Labelled frames: the
          clean ones (no noise at the frame); a safe label (<= 0) needs >= `min_lookahead` steps of look-ahead unless
          the segment ends with the episode's termination (else the future is unknown).
    bc    the base policy (SimDist's pi_theta, warm start of MPPI): MSE on M4's noise-free output y (y_clean), on
          every frame (y_clean is recorded on noisy frames too). Absolute action in a rollout:
          a = (q^ - q_default) / action_scaling + y^ (model_shield.BCPolicy).
Outputs heads.pt (model_shield.StateHeads) + heads_metrics.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from active_adaptation.safety_methods.model_data import ModelDataset  # noqa: E402
from active_adaptation.safety_methods.model_shield import MLP, BCPolicy, Dynamics, StateHeads, TorchFK, head_features  # noqa: E402


def segment_end(ep_end_step, push, onset):
    """[T, N] last frame of each frame's segment: a segment ends at frame t if the step t -> t + 1 ends the episode
    (or the recording), applies a push, or starts a noise burst (frame t + 1 noisy, frame t clean)."""
    T, N = push.shape
    stop = ep_end_step | push | onset
    seg = torch.empty(T, N, dtype=torch.long)
    nxt = torch.full((N,), T - 1, dtype=torch.long)
    for t in range(T - 1, -1, -1):
        nxt = torch.where(stop[t], torch.full_like(nxt, t), nxt)
        seg[t] = nxt
    return seg


def future_max(l, seg_end):
    T = l.shape[0]
    out = torch.empty_like(l)
    acc = l[T - 1].clone()
    out[T - 1] = acc
    for t in range(T - 2, -1, -1):
        same = seg_end[t] == seg_end[t + 1]
        acc = torch.where(same, torch.maximum(l[t], acc), l[t])
        out[t] = acc
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dynamics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--min_lookahead", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--data_device", default="cpu")
    ap.add_argument("--max_shards", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heads", nargs="+", default=["v_mc", "bc"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    t0 = time.time()
    ds = ModelDataset(a.data, device=a.data_device, seed=a.seed, max_shards=a.max_shards)
    dyn = Dynamics(a.dynamics, dev)
    H, S, A, T, N = dyn.H, ds.S, ds.A, ds.T, ds.N
    assert H == 5 and S == dyn.S and A == dyn.A

    # ---- labels [T, N] (CPU)
    margin = ds.extra["margin"].float()
    noisy = ds.extra["noisy"].bool()
    nxt_new = torch.zeros_like(ds.done)
    nxt_new[:-1] = ds.ep[1:] != ds.ep[:-1]
    nxt_new[-1] = True
    ep_end_step = ds.done | nxt_new
    onset = torch.zeros_like(noisy)
    onset[:-1] = noisy[1:] & ~noisy[:-1]
    seg = segment_end(ep_end_step, ds.push, onset)
    mc = future_max(margin, seg)
    tt = torch.arange(T)[:, None].expand(T, N)
    look = seg - tt
    term_end = torch.gather(ds.terminated, 0, seg)       # the segment ends with the episode's termination
    mc_ok = ~noisy & ((mc > 0) | (look >= a.min_lookahead) | term_end)
    y_bc = ds.extra["y_clean"]                           # [T, N, A] float16
    info = {"frames": T * N, "mc_frames": int(mc_ok.sum()), "frac_mc_unsafe": float((mc[mc_ok] > 0).float().mean()),
            "noisy_frac": float(noisy.float().mean()), "onsets": int(onset.sum()), "reset_check": ds.reset_check}
    print(f"[m4_heads] {json.dumps(info)}", flush=True)

    s_mean, s_std = dyn.sa_mean[:S], dyn.sa_std[:S]
    a_mean, a_std = dyn.sa_mean[S:], dyn.sa_std[S:]

    def feats(i):
        w = ds.gather(i, range(-H, 1)).to(dev, non_blocking=True)      # frames i-5 .. i
        sw = (w[:, 1:, :S] - s_mean) / s_std
        aw = (w[:, :H, S:] - a_mean) / a_std
        return torch.cat([sw.flatten(1), aw.flatten(1), dyn.norm_ctx(ds.ctx_of(i).to(dev))], -1)

    # consistency with the rollout-time features (model_shield.head_features)
    all_tr = ds.flat(torch.ones(T, N, dtype=torch.bool), "train")
    i_chk = all_tr[torch.tensor([0, 12345, 777777]) % len(all_tr)]
    w = ds.gather(i_chk, range(-H, 1)).to(dev)
    f_roll = head_features(dyn, w[..., :S], w[:, :H, S:], dyn.norm_ctx(ds.ctx_of(i_chk).to(dev)))[:, -1]
    assert torch.allclose(f_roll, feats(i_chk), atol=1e-5), "feature layouts differ"
    in_dim = f_roll.shape[-1]

    labels = {"v_mc": (mc, mc_ok, 1), "bc": (y_bc, torch.ones(T, N, dtype=torch.bool), A)}
    sd = {"in_dim": in_dim, "hidden": list(a.hidden), "gamma": 0.99, "dynamics_path": os.path.abspath(a.dynamics),
          "dataset_dir": os.path.abspath(a.data), "heads": list(a.heads), "out_dims": {}, "out_scale": {}, "val": {},
          "info": info, "args": vars(a),
          "action": {"joint_ids": ds.meta["action_joint_ids"], "scaling": ds.meta["action_scaling"],
                     "default_joint_pos": ds.meta["default_joint_pos"]},
          "note": "MLP(head_features) * out_scale; v_mc > 0 = M4 reaches the ground; bc = M4's hold-pose offset y"}
    gen = torch.Generator().manual_seed(a.seed)
    for name in a.heads:
        y, ok, od = labels[name]
        tr_idx, va_idx = ds.flat(ok, "train"), ds.flat(ok, "val")
        va_idx = va_idx[torch.randperm(len(va_idx), generator=gen)[:200000]]
        yf = y.reshape(T * N, *y.shape[2:])
        if name == "v_mc":
            pos = ds.flat(ok & (mc > 0), "train")
            neg = ds.flat(ok & (mc <= 0), "train")
            scale = 1.0
        else:
            scale = 1.0
        net = MLP(in_dim, od, list(a.hidden)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
        ev = {}
        for step in range(1, a.steps + 1):
            if name == "v_mc" and len(pos):
                hp = a.batch // 2
                i = torch.cat([pos[torch.randint(len(pos), (hp,), generator=gen)],
                               neg[torch.randint(len(neg), (a.batch - hp,), generator=gen)]])
            else:
                i = tr_idx[torch.randint(len(tr_idx), (a.batch,), generator=gen)]
            tgt = yf[i].float().to(dev)
            pr = net(feats(i))
            pr = pr.squeeze(-1) if od == 1 else pr
            loss = ((pr - tgt / scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 5000 == 0 or step == a.steps:
                net.eval()
                with torch.no_grad():
                    pr = torch.cat([net(feats(c)) for c in va_idx.split(20000)]) * scale
                    yy = yf[va_idx].float().to(dev)
                    if od == 1:
                        pr = pr.squeeze(-1)
                        ev = {"mse": float(((pr - yy) ** 2).mean()), "r2": float(1 - ((pr - yy) ** 2).mean() / yy.var()),
                              "invariant_acc": float(((pr <= 0) == (yy <= 0)).float().mean()),
                              "unsafe_recall": float((pr[yy > 0] > 0).float().mean()),
                              "safe_recall": float((pr[yy <= 0] <= 0).float().mean())}
                    else:
                        r2 = 1 - ((pr - yy) ** 2).mean(0) / yy.var(0).clamp_min(1e-8)
                        ev = {"rmse": float(((pr - yy) ** 2).mean().sqrt()), "r2_mean": float(r2.mean()),
                              "r2_min": float(r2.min()), "y_std": float(yy.std())}
                net.train()
                print(f"[m4_heads] {name} step {step} loss {loss.item():.4f} val " +
                      " ".join(f"{k}={v:.4g}" for k, v in ev.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        sd[name] = net.state_dict()
        sd["out_dims"][name] = od
        sd["out_scale"][name] = scale
        sd["val"][name] = ev
        torch.save(sd, a.out)

    # ---- checks on the val columns
    heads = StateHeads(a.out, dev)
    fk = TorchFK(ds.meta["joint_names"], dev)
    chk = ds.flat(torch.ones(T, N, dtype=torch.bool), "val")
    chk = chk[torch.randperm(len(chk), generator=gen)[:100000]]
    st = ds.sa[chk.to(ds.sa.device)][:, :S].to(dev)
    l_fk = fk.margin(st[:, dyn.sl["root_pos"]], st[:, dyn.sl["root_quat"]], st[:, dyn.sl["joint_pos"]])
    l_rec = margin.reshape(-1)[chk].to(dev)
    checks = {"fk_margin_agree": float((l_fk == l_rec).float().mean())}
    # fall warning: terminated val episodes, V > 0 on a clean frame before the first ground contact
    if "v_mc" in a.heads:
        val_ep = ds.is_val_col[ds.ep_col]
        ep_term = torch.zeros(ds.E, dtype=torch.bool)
        ep_term[ds.ep[ds.terminated]] = True
        cand = (val_ep & ep_term).nonzero().squeeze(-1)[:3000]
        warned, leads, n_fall = 0, [], 0
        for e in cand.tolist():
            t_s, n = int(ds.ep_start_t[e]), int(ds.ep_col[e])
            m = margin[t_s:, n]
            idx = (m > 0).nonzero()
            if len(idx) == 0:
                continue
            tc = int(idx[0])
            if tc == 0:
                continue
            n_fall += 1
            fi = (torch.arange(t_s, t_s + tc) * N + n)
            cl = ~noisy[t_s:t_s + tc, n]
            with torch.no_grad():
                v = heads("v_mc", feats(fi))
            al = ((v > 0).cpu() & cl).nonzero()
            if len(al):
                warned += 1
                leads.append((tc - int(al[0])) * float(ds.meta["step_dt"]))
        checks |= {"fall_episodes": n_fall, "fall_warned": warned / max(n_fall, 1),
                   "lead_s_median": float(np.median(leads)) if leads else float("nan")}
    # BC rolled through the model vs the recorded clean M4 trajectory (and vs the recorded actions, open loop)
    if "bc" in a.heads:
        K = a.horizon
        okK = ds.steps_ok(K)
        nz_cum = torch.cat([torch.zeros(1, N, dtype=torch.int32), noisy.int().cumsum(0, dtype=torch.int32)])
        clean_w = (nz_cum[(torch.arange(T) + K).clamp_max(T)] - nz_cum[:T]) == 0
        wi = ds.flat(okK & clean_w, "val")
        wi = wi[torch.randperm(len(wi), generator=gen)[:4096]]
        if len(wi) == 0:
            print("[m4_heads] no clean 25-step val windows for the bc check", flush=True)
    if "bc" in a.heads and len(wi):
        bc = BCPolicy(heads, dyn)
        w = ds.gather(wi, range(-H, K + 1)).to(dev)                     # frames t-5 .. t+K
        ctx_n = dyn.norm_ctx(ds.ctx_of(wi).to(dev))
        s_hist, a_hist = w[:, 1:H + 1, :S], w[:, :H, S:]
        with torch.no_grad():
            S_bc, A_bc = bc.rollout(s_hist, a_hist, ctx_n, K)
            S_rec, _ = dyn.rollout(s_hist, a_hist[:, 1:], ctx_n, w[:, H:H + K, S:])
        true = w[:, -1, :S]
        jp = dyn.sl["joint_pos"]
        checks |= {"bc_rollout_joint_rmse": float((S_bc[:, -1, jp] - true[:, jp]).pow(2).mean().sqrt()),
                   "rec_rollout_joint_rmse": float((S_rec[:, -1, jp] - true[:, jp]).pow(2).mean().sqrt()),
                   "bc_rollout_root_err": float((S_bc[:, -1, :3] - true[:, :3]).norm(dim=-1).mean()),
                   "rec_rollout_root_err": float((S_rec[:, -1, :3] - true[:, :3]).norm(dim=-1).mean()),
                   "bc_first_action_rmse": float((A_bc[:, H] - w[:, H, S:]).pow(2).mean().sqrt())}
    sd = torch.load(a.out, map_location="cpu", weights_only=False)
    sd["checks"] = checks
    torch.save(sd, a.out)
    print(f"[m4_heads] checks {json.dumps(checks)}", flush=True)
    with open(os.path.splitext(a.out)[0] + "_metrics.json", "w") as f:
        json.dump({"info": info, "val": sd["val"], "checks": checks, "args": vars(a)}, f, indent=1)
    print(f"[m4_heads] saved {a.out} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
