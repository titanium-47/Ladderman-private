"""Statistics + plots of the online M4 finetuning (finetune_m4_online.sh layout), optionally posted to wandb.

    python scripts/safety_methods/summarize_finetune.py <root> [--wandb]

<root>/<env>/eval_ep0/rollouts.npz              the original M4 (expert -> M4 at the MC alarm), 100 episodes
<root>/<env>/ls<LS>/eval_ep<k>/rollouts.npz     the same with M4 finetuned online for k rollouts (learning_starts LS)
<root>/<env>/ls<LS>/episodes.npz                the finetuning rollouts (finetune_m4_online.py)

Per env, learning_starts and finetune count k (0 = the original M4, shared by both LS), over the eval episodes (± s.e.):
fall rate, time to fall, max / mean per-step damage (summarize_eval.summarize), peak torso climb and progress fraction
(summarize_eval.progress_metrics), switch rate / time.
Writes <root>/finetune_stats.npz, <root>/results.md, <root>/plots/ft_<stat>__<env>.png, ft_overview.png,
ft_learning_curve__<env>.png. --wandb posts eval/<stat> (x = eval/finetune_episodes) and a table to each finetune's run
(resumed by <root>/<env>/ls<LS>/wandb_id.txt).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(FILE_PATH, "..", "..")))
from scripts.safety_methods.summarize_eval import ENV_TITLES, mean_se, progress_metrics, summarize  # noqa: E402

ENVS = ["rung_removal", "shaky_rungs", "ladder_friction_drop"]
STATS = {  # key: (axis label, subtitle)
    "fall_rate": ("fall rate (%)", "eval episodes with a ground contact"),
    "time_to_fall": ("time to fall (s)", "episode start → first ground contact, episodes that fell"),
    "max_damage": ("max per-step damage", "max over the episode of the damage penalty"),
    "mean_damage": ("mean per-step damage", "mean over the episode's steps"),
    "peak_climb": ("peak torso climb (m)", "max torso height − start height"),
    "progress": ("progress fraction", "reference torso path reached"),
}
# dataviz reference palette, categorical slots 1-2 (one per learning_starts value)
LS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def eval_row(d, sub):
    """Stats of the single expert_sv_m4 method in <d>/<sub>/rollouts.npz."""
    rows, _, methods = summarize(d, [sub])
    assert methods == ["expert_sv_m4"], methods
    r = dict(rows[(sub, "expert_sv_m4")])
    p = progress_metrics(d, [sub])
    for k in ("peak_climb", "progress", "torso_err"):
        r[k] = p[(sub, "expert_sv_m4")][k]
    return r


def collect(root, envs):
    """{env: {"ls": [LS], "k": [0, ...], "rows": {(ls or None, k): row}}}"""
    out = {}
    for e in envs:
        de = os.path.join(root, e)
        if not os.path.isdir(de):
            continue
        res = {"rows": {}, "ls": [], "k": [0], "train": {}}
        if os.path.exists(os.path.join(de, "eval_ep0", "rollouts.npz")):
            res["rows"][(None, 0)] = eval_row(de, "eval_ep0")
        lsd = [p for p in glob.glob(os.path.join(de, "ls*")) if re.fullmatch(r"ls\d+", os.path.basename(p))]
        for dl in sorted(lsd, key=lambda p: -int(os.path.basename(p)[2:])):
            ls = int(os.path.basename(dl)[2:])
            res["ls"].append(ls)
            for dk in glob.glob(os.path.join(dl, "eval_ep*")):
                if not os.path.exists(os.path.join(dk, "rollouts.npz")):
                    continue
                k = int(os.path.basename(dk)[7:])
                res["rows"][(ls, k)] = eval_row(dl, os.path.basename(dk))
                if k not in res["k"]:
                    res["k"].append(k)
            if os.path.exists(os.path.join(dl, "episodes.npz")):
                res["train"][ls] = dict(np.load(os.path.join(dl, "episodes.npz")))
        res["k"].sort()
        out[e] = res
    return out


def row(res, ls, k):
    return res["rows"].get((None, 0) if k == 0 else (ls, k))


def series(res, ls, key):
    ks = [k for k in res["k"] if row(res, ls, k) is not None]
    a = np.array([row(res, ls, k)[key][:2] for k in ks], float).reshape(-1, 2)
    return np.array(ks), a[:, 0], a[:, 1]


def style(ax):
    ax.grid(color="#e6e6e6", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def plot(root, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)

    def lines(ax, e, key, legend=True):
        res = data[e]
        for i, ls in enumerate(res["ls"]):
            k, mu, se = series(res, ls, key)
            c = LS_COLORS[i % len(LS_COLORS)]
            ax.errorbar(k, mu, yerr=se, color=c, marker="o", ms=5, lw=2, capsize=3, zorder=3,
                        label=f"updates from {ls} transitions")
            if len(k):
                ax.annotate(f"{mu[-1]:.2f}", (k[-1], mu[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=c)
        if (None, 0) in res["rows"]:
            mu0 = res["rows"][(None, 0)][key][0]
            ax.axhline(mu0, color="#9a9a9a", ls="--", lw=1, zorder=1)
            ax.annotate(f"original M4 {mu0:.2f}", (0, mu0), xytext=(4, 4), textcoords="offset points", fontsize=8,
                        color="#555")
        ax.set_xticks(res["k"])
        ax.set_xlabel("online finetuning rollouts")
        ax.set_ylabel(STATS[key][0])
        style(ax)
        if legend and res["ls"]:
            ax.legend(frameon=False, fontsize=8)

    for e in data:
        n = row(data[e], None, 0) or next(iter(data[e]["rows"].values()), None)
        n = n["fall_rate"][2] if n else 0
        for key, (ylab, sub) in STATS.items():
            fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
            lines(ax, e, key)
            ax.set_title(f"{ENV_TITLES.get(e, e)}: expert → finetuned M4 (MC value), {ylab}\n{sub} "
                         f"(n = {n} eval episodes, ± s.e.)", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(pdir, f"ft_{key}__{e}.png"))
            plt.close(fig)
    envs = list(data)
    fig, axs = plt.subplots(len(STATS), len(envs), figsize=(5.2 * len(envs), 3.0 * len(STATS)), dpi=110, squeeze=False)
    for j, e in enumerate(envs):
        for i, key in enumerate(STATS):
            lines(axs[i, j], e, key, legend=(i == 0 and j == 0))
        axs[0, j].set_title(ENV_TITLES.get(e, e), fontsize=10)
    fig.suptitle("expert → M4 at the MC alarm, M4 finetuned online on the same env (eval: 100 episodes, ± s.e.)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(os.path.join(pdir, "ft_overview.png"))
    plt.close(fig)

    # learning curves of the finetuning rollouts
    W = 20
    for e in envs:
        tr = data[e]["train"]
        if not tr:
            continue
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), dpi=130)
        for i, ls in enumerate(sorted(tr, reverse=True)):
            ep, c = tr[ls], LS_COLORS[i % len(LS_COLORS)]
            dt = float(ep["dt"])
            x = np.arange(1, len(ep["fell"]) + 1)
            sw = ep["switched"].astype(bool)
            f = np.where(sw, ep["fell_after_switch"], np.nan).astype(float)
            surv = np.where(sw, ep["m4_steps"] * dt, np.nan)

            def roll(v):
                return np.array([np.nanmean(v[max(0, t - W + 1):t + 1]) if np.isfinite(v[max(0, t - W + 1):t + 1]).any()
                                 else np.nan for t in range(len(v))])
            lab = f"updates from {ls} transitions"
            axs[0].plot(x, 100 * roll(f), color=c, lw=2, label=lab)
            axs[1].plot(x, roll(surv), color=c, lw=2, label=lab)
            axs[1].scatter(x, surv, color=c, s=6, alpha=0.3, lw=0)
            axs[2].plot(x, roll(ep["max_damage"].astype(float)), color=c, lw=2, label=lab)
            first = np.nonzero(ep["updates"] > 0)[0]
            if len(first):
                for a in axs:
                    a.axvline(first[0] + 1, color=c, ls=":", lw=1)
        axs[0].set_ylabel(f"fall rate after switch (%, rolling {W})")
        axs[1].set_ylabel(f"M4 time before contact / clip end (s)")
        axs[2].set_ylabel(f"max per-step damage (rolling {W})")
        for a in axs:
            a.set_xlabel("finetuning rollout")
            style(a)
        axs[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{ENV_TITLES.get(e, e)}: online finetuning rollouts (dotted: first SAC update)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"ft_learning_curve__{e}.png"))
        plt.close(fig)


def save(root, data):
    out = {"envs": np.array(list(data)), "stats": np.array(list(STATS)),
           "readme": "<env>__ls<LS>__<stat>[k] mean / _se over the eval episodes at finetune counts <env>__ls<LS>__k "
                     "(k = 0: the original M4); train__<env>__ls<LS>__<key>: per finetuning rollout (episodes.npz)"}
    md = ["# Online M4 finetuning: expert → M4 at the MC alarm, finetuned on the same env\n"]
    for e, res in data.items():
        md.append(f"\n## {ENV_TITLES.get(e, e)}\n")
        md.append("| learning_starts | rollouts | " + " | ".join(STATS[k][0] for k in STATS) + " |")
        md.append("|---|---|" + "---|" * len(STATS))
        for ls in res["ls"]:
            k, _, _ = series(res, ls, "fall_rate")
            out[f"{e}__ls{ls}__k"] = k
            for key in list(STATS) + ["switch_rate", "switch_time", "torso_err"]:
                _, mu, se = series(res, ls, key)
                out[f"{e}__ls{ls}__{key}"], out[f"{e}__ls{ls}__{key}_se"] = mu, se
            for kk in k:
                r = row(res, ls, kk)
                md.append(f"| {ls} | {kk} | " + " | ".join(f"{r[s][0]:.2f} ± {r[s][1]:.2f}" for s in STATS) + " |")
        for ls, ep in res["train"].items():
            for key, v in ep.items():
                out[f"train__{e}__ls{ls}__{key}"] = v
    np.savez(os.path.join(root, "finetune_stats.npz"), **out)
    with open(os.path.join(root, "results.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def post_wandb(root, data, project="ladderman"):
    import wandb
    for e, res in data.items():
        for ls in res["ls"]:
            d = os.path.join(root, e, f"ls{ls}")
            idf = os.path.join(d, "wandb_id.txt")
            if not os.path.exists(idf):
                continue
            run = wandb.init(project=project, id=open(idf).read().strip(), resume="allow", dir=d)
            run.define_metric("eval/finetune_episodes")
            run.define_metric("eval/*", step_metric="eval/finetune_episodes")
            cols = ["finetune_episodes"] + list(STATS) + ["switch_rate", "switch_time"]
            tab = wandb.Table(columns=cols)
            for k in res["k"]:
                r = row(res, ls, k)
                if r is None:
                    continue
                vals = {s: r[s][0] for s in cols[1:]}
                run.log({"eval/finetune_episodes": k, **{f"eval/{s}": v for s, v in vals.items()},
                         **{f"eval/{s}_se": r[s][1] for s in STATS}})
                tab.add_data(k, *vals.values())
            run.log({"eval/table": tab})
            run.finish()
            print(f"[wandb] posted the evals of {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    data = collect(a.root, a.envs)
    data = {e: r for e, r in data.items() if r["rows"]}
    if not data:
        print("no evals found")
        return
    save(a.root, data)
    plot(a.root, data)
    if a.wandb:
        post_wandb(a.root, data)


if __name__ == "__main__":
    main()
