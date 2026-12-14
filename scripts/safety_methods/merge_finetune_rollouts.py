"""Merge the online-finetune eval rollouts of every checkpoint into one viser_eval.py root, one "method" per checkpoint.

    python scripts/safety_methods/merge_finetune_rollouts.py <finetune root> [--episodes 25]
    python scripts/safety_methods/viser_eval.py --root <finetune root>/viser

<root>/<env>/eval_ep0/rollouts.npz (the original M4) and <root>/<env>/ls<LS>/eval_ep<k>/rollouts.npz (finetune_m4_online.sh
layout, all expert -> M4 at the MC alarm) -> <root>/viser/<env>/rollouts.npz with methods "original M4",
"ls<LS> · <k> rollouts", ...; the first `episodes` episodes of each (the same env indices and eval seed, so episode j
starts from comparable randomization in every checkpoint). The method names carry the fall rate of the full eval.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

ENVS = ["rung_removal", "shaky_rungs", "ladder_friction_drop"]


def sources(root, env):
    out = []
    p0 = os.path.join(root, env, "eval_ep0", "rollouts.npz")
    if os.path.exists(p0):
        out.append(("original M4", p0))
    lsd = [p for p in glob.glob(os.path.join(root, env, "ls*")) if re.fullmatch(r"ls\d+", os.path.basename(p))]
    for dl in sorted(lsd, key=lambda p: -int(os.path.basename(p)[2:])):
        ls = int(os.path.basename(dl)[2:])
        ks = sorted(int(os.path.basename(p)[7:]) for p in glob.glob(os.path.join(dl, "eval_ep*"))
                    if os.path.exists(os.path.join(p, "rollouts.npz")))
        for k in ks:
            out.append((f"finetuned {k} rollouts (updates from {ls})", os.path.join(dl, f"eval_ep{k}", "rollouts.npz")))
    return out


def merge(srcs, K):
    ds = [np.load(p) for _, p in srcs]
    T = max(d["valid"].shape[1] for d in ds)
    N0 = ds[0]["method_id"].shape[0]
    out, methods = {}, []
    for (name, _), d in zip(srcs, ds):
        fell = d["fell"].astype(bool)
        methods.append(f"{name}: falls {100 * fell.mean():.0f}% of {len(fell)}")
    for key in ds[0].files:
        if key == "meta":
            continue
        a0 = ds[0][key]
        if a0.ndim >= 2 and a0.shape[0] == N0 and a0.shape[1] == ds[0]["valid"].shape[1]:   # per frame [N, T, ...]
            parts = []
            for d in ds:
                a = d[key][:K]
                pad = T - a.shape[1]
                if pad:
                    fill = np.nan if a.dtype.kind == "f" else 0
                    a = np.concatenate([a, np.full((a.shape[0], pad, *a.shape[2:]), fill, a.dtype)], 1)
                parts.append(a)
            out[key] = np.concatenate(parts)
        elif a0.ndim >= 1 and a0.shape[0] == N0 and key not in ("joint_names", "ladder_names", "ladder_size", "term_keys"):
            out[key] = np.concatenate([d[key][:K] for d in ds])                                # per episode [N, ...]
        else:
            out[key] = a0                                                                     # static
    out["method_id"] = np.repeat(np.arange(len(ds)), K)
    out["methods"] = np.array(methods)
    meta = json.loads(str(ds[0]["meta"]))
    meta.update(methods=methods, episodes_per_method=K, sources=[p for _, p in srcs],
                note="online M4 finetune checkpoints, expert -> M4 at the MC value alarm (merge_finetune_rollouts.py)")
    out["meta"] = json.dumps(meta)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--envs", nargs="*", default=ENVS)
    a = ap.parse_args()
    for e in a.envs:
        srcs = sources(a.root, e)
        if not srcs:
            continue
        out = merge(srcs, a.episodes)
        d = os.path.join(a.root, "viser", e)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "rollouts.npz"), **out)
        print(f"[merge] {e}: {len(srcs)} checkpoints x {a.episodes} episodes -> {d}/rollouts.npz")
        for m in out["methods"]:
            print(f"    {m}")


if __name__ == "__main__":
    main()
