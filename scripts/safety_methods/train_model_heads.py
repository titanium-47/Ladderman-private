"""Heads on the dynamics model's state space for the model-based shield (simdist.md), + the damage-shield threshold.

    python scripts/safety_methods/train_model_heads.py --dataset <dir> --dynamics <dynamics.pt> --out <heads.pt>

Same dataset and 90 / 10 env-column split (seed 0) as train_dynamics.py. Input: state-history features
(model_shield.head_features: s_{t-4..t}, a_{t-5..t-1}, ladder context, the dynamics model's normalization); frames with
ep_t >= 5 (the whole window inside the episode).

    v_mc    MSE on the Monte-Carlo label max_{k >= t} margin(s_k) within the frame's segment (segments end at every
            push and at the episode end), class-balanced batches: train_values.py `sv` on the new input
    d_hat   MSE on the damage at the state = the damage penalty of the step into it (reward units), -reward_damage[t-1]
    v_dmg   MSE on the discounted MC damage-to-go sum_{j >= t} gamma^{j-t} d_j (the damage of step j -> j+1) up to the
            episode end; frames whose episode is still running at the end of the recording with < 300 steps left are
            dropped (gamma^300 ~ 0.05)

Threshold of the damage shield: on val windows of unperturbed climbs (no push in [t - 100, t + K], no ground contact in
the episode up to t + K, the episode runs to t + K), the expert's nominal chunk a_k = r_{t+k} + (a_t - r_t)
(r = the recorded ref_joint_pos_ obs) is rolled through the dynamics model; thresh = the 98th percentile of its cost.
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

from active_adaptation.safety_methods.data import SafetyDataset  # noqa: E402
from active_adaptation.safety_methods.model_shield import (MLP, Dynamics, Scorer, StateHeads, TorchFK,  # noqa: E402
                                                           head_features)

STATE_PARTS = ["root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel"]


def future_max(l, seg_end):
    """[T, N] max_{t <= k <= seg_end} l[k]."""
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
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dynamics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--quantile", type=float, default=0.98)
    ap.add_argument("--min_left", type=int, default=300)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heads", nargs="+", default=["v_mc", "d_hat", "v_dmg"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    t0 = time.time()
    ds = SafetyDataset(a.dataset)
    dyn = Dynamics(a.dynamics, dev)
    H = dyn.H
    parts = []
    for k in STATE_PARTS:
        x = torch.from_numpy(np.array(ds.arr(k), dtype=np.float32))
        if k == "root_quat":
            x = torch.where(x[..., :1] < 0, -x, x)
        parts.append(x)
    s = torch.cat(parts, -1).to(dev)                                                   # [T, N, S]
    act = torch.from_numpy(np.array(ds.arr("action"), dtype=np.float32)).to(dev)       # [T, N, A]
    ctx = torch.cat([torch.from_numpy(np.array(ds.arr("ladder_pos"), dtype=np.float32)).flatten(2),
                     torch.from_numpy(np.array(ds.arr("ladder_quat"), dtype=np.float32)).flatten(2)], -1).to(dev)
    ctx_n = dyn.norm_ctx(ctx)
    T, N, S = s.shape
    rg = list(ds.meta["reward_groups"])
    dmg = -torch.from_numpy(np.array(ds.arr("reward")[..., rg.index("damage")], dtype=np.float32)).to(dev)  # step t->t+1
    margin = torch.from_numpy(np.array(ds.arr("margin"), dtype=np.float32)).to(dev)
    ep_t = torch.from_numpy(np.array(ds.arr("ep_t"))).long().to(dev)
    done = torch.from_numpy(np.asarray(ds.arr("terminated")) | np.asarray(ds.arr("truncated"))).to(dev)
    push = torch.from_numpy(np.array(ds.arr("push_in_step"))).to(dev)
    ep_end = torch.from_numpy(ds.episode_end()).to(dev)
    seg_end = torch.from_numpy(ds.segment_end(split_at_push=True)).to(dev)
    ref = torch.from_numpy(np.array(ds.arr("obs_ref_joint_pos_"), dtype=np.float32)).to(dev)
    print(f"[heads] loaded {T} x {N} in {time.time() - t0:.0f}s; S={S} A={dyn.A}", flush=True)

    # ---- labels [T, N]
    tt = torch.arange(T, device=dev)[:, None].expand(T, N)
    mc = future_max(margin, seg_end)
    d_state = torch.zeros_like(dmg)
    d_state[1:] = dmg[:-1]
    v_dmg = torch.empty_like(dmg)
    acc = dmg[T - 1].clone()
    v_dmg[T - 1] = acc
    for t in range(T - 2, -1, -1):
        acc = torch.where(done[t], dmg[t], dmg[t] + a.gamma * acc)
        v_dmg[t] = acc
    feat_ok = ep_t >= H
    end_done = torch.gather(done, 0, ep_end)                 # the episode ends inside the recording
    vd_ok = feat_ok & (end_done | (T - 1 - tt >= a.min_left))
    mc_ok = feat_ok & (tt < seg_end)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(a.seed))
    n_val = max(1, int(round(N * a.val_frac)))
    is_val = torch.zeros(N, dtype=torch.bool, device=dev)
    is_val[perm[:n_val].to(dev)] = True
    tr, va = ~is_val[None], is_val[None]
    labels = {"v_mc": (mc, mc_ok), "d_hat": (d_state, feat_ok), "v_dmg": (v_dmg, vd_ok)}
    info = {"frames": T * N, "feat_frames": int(feat_ok.sum()), "frac_mc_unsafe": float((mc[mc_ok] > 0).float().mean()),
            "d_state_mean": float(d_state[feat_ok].mean()), "d_state_p99": float(torch.quantile(d_state[feat_ok][::7], 0.99)),
            "v_dmg_mean": float(v_dmg[vd_ok].mean()), "v_dmg_frames": int(vd_ok.sum())}
    print(f"[heads] {info}", flush=True)

    hist_s = torch.arange(-H + 1, 1, device=dev)
    hist_a = torch.arange(-H, 0, device=dev)

    def feats(t, n):
        sw = (s[t[:, None] + hist_s, n[:, None]] - dyn.sa_mean[:S]) / dyn.sa_std[:S]
        aw = (act[t[:, None] + hist_a, n[:, None]] - dyn.sa_mean[S:]) / dyn.sa_std[S:]
        return torch.cat([sw.flatten(1), aw.flatten(1), ctx_n[t, n]], -1)

    # consistency with the rollout-time features (model_shield.head_features)
    t_chk = torch.tensor([50, 400], device=dev)
    n_chk = torch.tensor([3, 7], device=dev)
    ok_chk = feat_ok[t_chk, n_chk]
    if ok_chk.all():
        Sb = torch.stack([s[t_chk + o, n_chk] for o in range(-H, 1)], 1)       # s_{t-5..t}  (M = H + 1)
        Ab = torch.stack([act[t_chk + o, n_chk] for o in range(-H, 0)], 1)     # a_{t-5..t-1}
        f_roll = head_features(dyn, Sb, Ab, ctx_n[t_chk, n_chk])[:, -1]
        assert torch.allclose(f_roll, feats(t_chk, n_chk), atol=1e-5), "feature layouts differ"

    in_dim = feats(t_chk[:1], n_chk[:1]).shape[-1]
    sd = {"in_dim": in_dim, "hidden": list(a.hidden), "gamma": a.gamma, "dynamics_path": os.path.abspath(a.dynamics),
          "dataset_dir": os.path.abspath(a.dataset), "out_scale": {}, "val": {}, "info": info, "args": vars(a),
          "note": "MLP(head_features) * out_scale; v_mc > 0 = the expert reaches the ground; d_hat / v_dmg in reward units"}
    if os.path.exists(a.out):     # keep heads that are not retrained this run
        old = torch.load(a.out, map_location="cpu", weights_only=False)
        for k in ("v_mc", "d_hat", "v_dmg"):
            if k in old and k not in a.heads:
                sd[k], sd["out_scale"][k], sd["val"][k] = old[k], old["out_scale"][k], old["val"].get(k)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    for name in a.heads:
        y, ok = labels[name]
        tr_idx = (ok & tr).nonzero()
        va_idx = (ok & va).nonzero()
        va_idx = va_idx[torch.randperm(len(va_idx), device=dev, generator=gen)[:200000]]
        if name == "v_mc":
            pos, neg = (ok & tr & (y > 0)).nonzero(), (ok & tr & (y <= 0)).nonzero()
            scale = 1.0
        else:
            scale = float(y[ok & tr].std().clamp_min(1e-6))
        net = MLP(in_dim, 1, list(a.hidden)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
        for step in range(1, a.steps + 1):
            if name == "v_mc":
                hp = a.batch // 2
                b = torch.cat([pos[torch.randint(len(pos), (hp,), device=dev, generator=gen)],
                               neg[torch.randint(len(neg), (a.batch - hp,), device=dev, generator=gen)]])
            else:
                b = tr_idx[torch.randint(len(tr_idx), (a.batch,), device=dev, generator=gen)]
            t, n = b[:, 0], b[:, 1]
            loss = ((net(feats(t, n)).squeeze(-1) - y[t, n] / scale) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 5000 == 0 or step == a.steps:
                net.eval()
                with torch.no_grad():
                    pr = torch.cat([net(feats(c[:, 0], c[:, 1])).squeeze(-1) * scale for c in va_idx.split(20000)])
                    yy = y[va_idx[:, 0], va_idx[:, 1]]
                    ev = {"mse": float(((pr - yy) ** 2).mean()), "r2": float(1 - ((pr - yy) ** 2).mean() / yy.var())}
                    if name == "v_mc":
                        ev |= {"invariant_acc": float(((pr <= 0) == (yy <= 0)).float().mean()),
                               "unsafe_recall": float((pr[yy > 0] > 0).float().mean()),
                               "safe_recall": float((pr[yy <= 0] <= 0).float().mean())}
                    else:
                        hi = yy > yy.quantile(0.95)
                        ev |= {"corr": float(torch.corrcoef(torch.stack([pr, yy]))[0, 1]),
                               "mae_top5pct": float((pr - yy)[hi].abs().mean()), "label_mean_top5pct": float(yy[hi].mean())}
                net.train()
                print(f"[heads] {name} step {step} loss {loss.item():.4f} val " +
                      " ".join(f"{k}={v:.4g}" for k, v in ev.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        sd[name] = net.state_dict()
        sd["out_scale"][name] = scale
        sd["val"][name] = ev
        torch.save(sd, a.out)

    # ---- threshold of the damage shield on unperturbed climbs (val columns)
    heads = StateHeads(a.out, dev)
    fk = TorchFK(ds.meta["joint_names"], dev)
    scorer = Scorer(dyn, heads, fk, a.gamma)
    K = a.horizon
    # FK margin vs the recorded margin (ground truth check of the kinematics)
    chk = feat_ok.nonzero()[torch.randperm(int(feat_ok.sum()), device=dev, generator=gen)[:100000]]
    st = s[chk[:, 0], chk[:, 1]]
    l_fk = fk.margin(st[:, dyn.sl["root_pos"]], st[:, dyn.sl["root_quat"]], st[:, dyn.sl["joint_pos"]])
    l_rec = margin[chk[:, 0], chk[:, 1]]
    fk_agree = float((l_fk == l_rec).float().mean())
    print(f"[heads] FK margin agrees with the recorded margin on {fk_agree:.4f} of 100k frames "
          f"(recorded unsafe {float((l_rec > 0).float().mean()):.3f}, fk unsafe {float((l_fk > 0).float().mean()):.3f})", flush=True)
    pc = torch.cat([torch.zeros(1, N, device=dev, dtype=torch.long), push.long().cumsum(0)])  # pushes in [0, t)
    lo = (tt - 100).clamp_min(0)
    hi = (tt + K + 1).clamp_max(T)
    no_push = (torch.gather(pc, 0, hi) - torch.gather(pc, 0, lo)) == 0
    # no ground contact from the episode start up to t + K
    cm = torch.empty_like(margin)
    accm = margin[0].clone()
    cm[0] = accm
    for t in range(1, T):
        accm = torch.where(ep_t[t] == 0, margin[t], torch.maximum(accm, margin[t]))
        cm[t] = accm
    ok_end = tt + K <= ep_end
    clean = torch.zeros_like(feat_ok)
    clean[:T - K] = (feat_ok & ok_end & no_push)[:T - K] & (cm[K:] <= 0) & va[0][None]
    widx = clean.nonzero()
    widx = widx[torch.randperm(len(widx), device=dev, generator=gen)[:40000]]
    costs, smc = [], []
    with torch.no_grad():
        for c in widx.split(2000):
            t, n = c[:, 0], c[:, 1]
            sh = torch.stack([s[t + o, n] for o in range(-H + 1, 1)], 1)
            ap_ = torch.stack([act[t + o, n] for o in range(-H + 1, 0)], 1)
            r = torch.stack([ref[t + k, n] for k in range(K)], 1)
            nom = r + (act[t, n] - ref[t, n])[:, None]
            kind = torch.ones(len(t), device=dev, dtype=torch.long)
            _, p = scorer(sh, ap_, ctx_n[t, n], nom, kind, torch.zeros(len(t), device=dev), nom)
            costs.append(p["cost_dmg"])
            smc.append(p["score_mc"])
    costs, smc = torch.cat(costs), torch.cat(smc)
    thr = float(torch.quantile(costs, a.quantile))
    sd = torch.load(a.out, map_location="cpu", weights_only=False)
    sd["thresholds"] = {"dmg": thr, "quantile": a.quantile, "windows": int(len(costs)),
                        "cost_median": float(costs.median()), "cost_p90": float(torch.quantile(costs, 0.9)),
                        "mc_shield_fire_rate_unperturbed": float((smc < 0).float().mean()), "fk_margin_agree": fk_agree}
    torch.save(sd, a.out)
    print(f"[heads] damage-shield threshold {json.dumps(sd['thresholds'])}", flush=True)
    with open(os.path.splitext(a.out)[0] + "_metrics.json", "w") as f:
        json.dump({"info": info, "val": sd["val"], "thresholds": sd["thresholds"]}, f, indent=1)
    print(f"[heads] saved {a.out} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
