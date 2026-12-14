"""Merge the record_plan eval runs (eval_methods.py record_plan=true) into one viser_eval.py root per env.

    python scripts/safety_methods/merge_mppi_rollouts.py <root> [--full <dyn_online root>]
    python scripts/safety_methods/viser_eval.py --root <root>/viser

<root>/base/<env>/rollouts.npz      methods [expert_sv_m4, expert_sv_mppi_m4] (pretrained dyn_k25)
<root>/ft<k>/<env>/rollouts.npz     methods [expert_sv_mppi_m4] with the dynamics finetuned online for k rollouts
-> <root>/viser/<env>/rollouts.npz with one "method" per (run, method), in that order. Keys a run lacks (the plan_* of
expert -> M4) are NaN-filled. --full adds the fall rate of the 100-episode evals (finetune_dyn_online.sh layout) to the
method names.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

ENVS = ["safety_training", "rung_removal", "shaky_rungs", "ladder_friction_drop"]
STATIC = ("joint_names", "ladder_names", "ladder_size", "term_keys", "methods")


M4_FULL = ["/home/sidhraja/projects/LadderMan/outputs/safety_eval/m4_online_incl57.0_sp0.25/{env}/eval_ep0",
           "/home/sidhraja/projects/LadderMan/outputs/safety_eval/incl57.0_sp0.25/{env}"]


def full_rate(full, env, run, m, m4_full=M4_FULL):
    """Fall rate (%) of the 100-episode eval of the same controller, if there is one."""
    if m == "expert_sv_m4":     # the Q-learning baseline evals (original M4), else the safety-methods eval
        for pat in m4_full:
            p = os.path.join(pat.format(env=env), "rollouts.npz")
            if os.path.exists(p):
                d = np.load(p)
                ms = json.loads(str(d["meta"]))["methods"]
                if m in ms:
                    return 100 * d["fell"][d["method_id"] == ms.index(m)].astype(bool).mean()
        return None
    if not full:
        return None
    p = os.path.join(full, env, "eval_ep0" if run == "base" else f"simdist/eval_ep{run[2:]}", "rollouts.npz")
    if not os.path.exists(p):
        return None
    return 100 * np.load(p)["fell"].astype(bool).mean()


def sources(root, env):
    out = []
    p = os.path.join(root, "base", env, "rollouts.npz")
    if os.path.exists(p):
        for m in json.loads(str(np.load(p)["meta"]))["methods"]:
            out.append(("base", m, p))
    fts = [d for d in glob.glob(os.path.join(root, "ft*")) if re.fullmatch(r"ft\d+", os.path.basename(d))]
    for d in sorted(fts, key=lambda d: int(os.path.basename(d)[2:])):
        p = os.path.join(d, env, "rollouts.npz")
        if os.path.exists(p):
            out.append((os.path.basename(d), "expert_sv_mppi_m4", p))
    return out


def label(run, m):
    if m == "expert_sv_m4":
        return "expert -> M4 (original SAC-HJ)"
    if run == "base":
        return "expert -> MPPI on M4, pretrained dynamics"
    return f"expert -> MPPI on M4, dynamics finetuned online {run[2:]} rollouts"


def merge(srcs, full, env):
    files = {p: np.load(p) for _, _, p in srcs}
    metas = {p: json.loads(str(f["meta"])) for p, f in files.items()}
    E = min(int(m["episodes_per_method"]) for m in metas.values())
    T = max(f["valid"].shape[1] for f in files.values())
    rows, names = [], []
    for run, m, p in srcs:
        f, meta = files[p], metas[p]
        mid = meta["methods"].index(m)
        sel = np.nonzero(f["method_id"] == mid)[0][:E]
        rows.append((p, sel))
        fell = f["fell"][sel].astype(bool)
        r = full_rate(full, env, run, m)
        names.append(f"{label(run, m)}: falls {fell.sum()}/{len(fell)}" + (f" (100-ep eval {r:.0f}%)" if r is not None else ""))
    keys, proto = [], {}
    for p, f in files.items():
        N0, T0 = f["method_id"].shape[0], f["valid"].shape[1]
        for k in f.files:
            if k == "meta" or k in proto:
                continue
            a = f[k]
            kind = "frame" if a.ndim >= 2 and a.shape[0] == N0 and a.shape[1] == T0 else \
                "ep" if a.ndim >= 1 and a.shape[0] == N0 and k not in STATIC else "static"
            proto[k] = (kind, a.shape, a.dtype)
            keys.append(k)
    out = {}
    for k in keys:
        kind, shape, dt = proto[k]
        if kind == "static":
            out[k] = next(files[p][k] for p in files if k in files[p].files)
            continue
        fill = np.nan if dt.kind == "f" else 0
        parts = []
        for p, sel in rows:
            f = files[p]
            if k in f.files:
                a = f[k][sel]
            else:
                sh = (len(sel), f["valid"].shape[1], *shape[2:]) if kind == "frame" else (len(sel), *shape[1:])
                a = np.full(sh, fill, dt)
            if kind == "frame" and a.shape[1] < T:
                a = np.concatenate([a, np.full((a.shape[0], T - a.shape[1], *a.shape[2:]), fill, a.dtype)], 1)
            parts.append(a.astype(dt, copy=False))
        out[k] = np.concatenate(parts)
    out["method_id"] = np.repeat(np.arange(len(rows)), E)
    out["methods"] = np.array(names)
    meta = dict(metas[srcs[0][2]])
    for p in files:   # the planner config of a record_plan run
        if "mppi_m4" in metas[p]:
            meta["mppi_m4"] = metas[p]["mppi_m4"]
    meta.update(methods=names, episodes_per_method=E, sources=[f"{p}:{m}" for _, m, p in srcs],
                note="expert -> M4 vs expert -> MPPI on M4 (SimDist), record_plan runs (merge_mppi_rollouts.py)")
    out["meta"] = json.dumps(meta)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--full", default=None, help="finetune_dyn_online.sh output root (100-episode fall rates)")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    a = ap.parse_args()
    for e in a.envs:
        srcs = sources(a.root, e)
        if not srcs:
            continue
        out = merge(srcs, a.full, e)
        d = os.path.join(a.root, "viser", e)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "rollouts.npz"), **out)
        print(f"[merge] {e}: {len(srcs)} methods x {json.loads(str(out['meta']))['episodes_per_method']} episodes "
              f"-> {d}/rollouts.npz")
        for m in out["methods"]:
            print(f"    {m}")


if __name__ == "__main__":
    main()
