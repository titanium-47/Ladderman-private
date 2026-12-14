"""SimDist-style online dynamics finetuning (finetune_dyn_online.sh) next to the online SAC finetuning of M4
(finetune_m4_online.sh, branch online-finetune): the same stats, plots and layout as summarize_finetune.py, both on
one set of axes.

    python scripts/safety_methods/summarize_finetune_simdist.py <simdist_root> [--qlearning <m4_online root>] [--wandb]

<simdist_root>/<env>/eval_ep0/rollouts.npz            expert -> MPPI on M4 with the pretrained dynamics (dyn_k25)
<simdist_root>/<env>/simdist/eval_ep<k>/rollouts.npz  the same with the dynamics finetuned online for k rollouts
<simdist_root>/<env>/simdist/episodes.npz             the finetuning rollouts (finetune_dyn_online.py)
<qlearning root>/<env>/eval_ep0, ls<LS>/eval_ep<k>, ls<LS>/episodes.npz   expert -> M4 (SAC finetuning)

Writes into <simdist_root>: finetune_stats.npz, results.md, plots/ft_<stat>__<env>.png, ft_overview.png,
ft_learning_curve__<env>.png (fall rate after the switch, time the safety controller acts before contact, max damage).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(FILE_PATH, "..", "..")))
from scripts.safety_methods.summarize_eval import ENV_TITLES, progress_metrics, summarize  # noqa: E402

ENVS = ["safety_training", "rung_removal", "shaky_rungs", "ladder_friction_drop"]
QL_DEFAULT = "/home/sidhraja/projects/LadderMan/outputs/safety_eval/m4_online_incl57.0_sp0.25"
STATS = {  # summarize_finetune.STATS
    "fall_rate": ("fall rate (%)", "eval episodes with a ground contact"),
    "time_to_fall": ("time to fall (s)", "episode start → first ground contact, episodes that fell"),
    "max_damage": ("max per-step damage", "max over the episode of the damage penalty"),
    "mean_damage": ("mean per-step damage", "mean over the episode's steps"),
    "peak_climb": ("peak torso climb (m)", "max torso height − start height"),
    "progress": ("progress fraction", "reference torso path reached"),
}
# series: (label, color); Q-learning keeps summarize_finetune's slots 1-2, SimDist slot 5 (pink)
SERIES = {"ql1000": ("Q-learning (SAC on M4), learning_starts 1000", "#257de0"),
          "ql250": ("Q-learning (SAC on M4), learning_starts 250", "#f47230"),
          "simdist": ("SimDist (dynamics finetuned, MPPI on M4)", "#ee7fac")}
BASE = {"ql": ("original M4", "#9a9a9a"), "simdist": ("MPPI on M4, pretrained dynamics", "#c76b98")}


def eval_row(d, sub):
    rows, _, methods = summarize(d, [sub])
    assert len(methods) == 1, methods
    m = methods[0]
    r = dict(rows[(sub, m)])
    p = progress_metrics(d, [sub])
    for k in ("peak_climb", "progress", "torso_err"):
        r[k] = p[(sub, m)][k]
    return r


LOG_RE = re.compile(r"\[dft \S+ ep (\d+)\] switched (\d+)/(\d+) fell (\d+) \(after switch (\d+)\).*?upd (\d+)")


def log_episodes(path):
    """Per-rollout rows from the per-batch lines of finetune.log, for runs that are still going (episodes.npz is only
    written at the save points). Only the switch and fall counts are logged, so the time and damage panels are NaN and
    the falls inside a batch are assigned to its first rollouts (exact for rolling means over whole batches)."""
    if not os.path.exists(path):
        return None
    sw, fa, upd, c, seen = [], [], [], 0, set()
    with open(path, errors="ignore") as f:
        for m in LOG_RE.finditer(f.read()):
            k, ns, nr, _, nf, nu = map(int, m.groups())
            if k in seen:
                continue
            seen.add(k)
            sw += [1] * ns + [0] * (nr - ns)
            fa += [1] * nf + [0] * (nr - nf)
            upd += [c] * nr  # updates done before these rollouts
            c += nu
    if not sw:
        return None
    n = len(sw)
    return {"switched": np.array(sw), "fell_after_switch": np.array(fa), "fell": np.array(fa),
            "updates": np.array(upd), "m4_steps": np.full(n, np.nan), "max_damage": np.full(n, np.nan),
            "dt": 0.02}


def collect(sd_root, ql_root, envs):
    """{env: {"series": {name: {k: row}}, "base": {kind: row}, "train": {name: episodes}}}"""
    out = {}
    for e in envs:
        res = {"series": {}, "base": {}, "train": {}}
        de = os.path.join(sd_root, e)
        if os.path.exists(os.path.join(de, "eval_ep0", "rollouts.npz")):
            res["base"]["simdist"] = eval_row(de, "eval_ep0")
        ds = os.path.join(de, "simdist")
        rows = {}
        for dk in glob.glob(os.path.join(ds, "eval_ep*")):
            if os.path.exists(os.path.join(dk, "rollouts.npz")):
                rows[int(os.path.basename(dk)[7:])] = eval_row(ds, os.path.basename(dk))
        if rows:
            res["series"]["simdist"] = rows
        if os.path.exists(os.path.join(ds, "episodes.npz")):
            res["train"]["simdist"] = dict(np.load(os.path.join(ds, "episodes.npz")))
        lg = log_episodes(os.path.join(ds, "finetune.log"))
        if lg is not None and len(lg["fell"]) > len(res["train"].get("simdist", {}).get("fell", [])):
            res["train"]["simdist"] = lg
        dq = os.path.join(ql_root, e) if ql_root else None
        if dq and os.path.isdir(dq):
            if os.path.exists(os.path.join(dq, "eval_ep0", "rollouts.npz")):
                res["base"]["ql"] = eval_row(dq, "eval_ep0")
            for dl in glob.glob(os.path.join(dq, "ls*")):
                if not re.fullmatch(r"ls\d+", os.path.basename(dl)):
                    continue
                name = "ql" + os.path.basename(dl)[2:]
                rows = {}
                for dk in glob.glob(os.path.join(dl, "eval_ep*")):
                    if os.path.exists(os.path.join(dk, "rollouts.npz")):
                        rows[int(os.path.basename(dk)[7:])] = eval_row(dl, os.path.basename(dk))
                if rows:
                    res["series"][name] = rows
                if os.path.exists(os.path.join(dl, "episodes.npz")):
                    res["train"][name] = dict(np.load(os.path.join(dl, "episodes.npz")))
        if res["series"] or res["base"]:
            out[e] = res
    return out


def series(res, name, key):
    """k = 0 is the series' own baseline (SimDist: pretrained dynamics; Q-learning: original M4)."""
    rows = dict(res["series"].get(name, {}))
    b = res["base"].get("simdist" if name == "simdist" else "ql")
    if b is not None:
        rows[0] = b
    ks = sorted(rows)
    a = np.array([rows[k][key][:2] for k in ks], float).reshape(-1, 2)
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
        ks_all = {0}
        for name in [n for n in SERIES if n in res["series"]]:
            k, mu, se = series(res, name, key)
            lab, c = SERIES[name]
            ax.errorbar(k, mu, yerr=se, color=c, marker="o", ms=5, lw=2, capsize=3, zorder=3, label=lab)
            if len(k):
                ax.annotate(f"{mu[-1]:.2f}", (k[-1], mu[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=c)
            ks_all |= set(k.tolist())
        for kind, (lab, c) in BASE.items():
            if kind in res["base"]:
                mu0 = res["base"][kind][key][0]
                ax.axhline(mu0, color=c, ls="--", lw=1, zorder=1)
                ax.annotate(f"{lab} {mu0:.2f}", (0, mu0), xytext=(4, 4 if kind == "ql" else -10),
                            textcoords="offset points", fontsize=8, color=c)
        ax.set_xticks(sorted(ks_all))
        ax.set_xlabel("online finetuning rollouts")
        ax.set_ylabel(STATS[key][0])
        style(ax)
        if legend:
            ax.legend(frameon=False, fontsize=7)

    for e in data:
        for key, (ylab, sub) in STATS.items():
            fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
            lines(ax, e, key)
            ax.set_title(f"{ENV_TITLES.get(e, e)}: expert → safety controller at the MC alarm, {ylab}\n{sub} "
                         f"(100 eval episodes, ± s.e.)", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(pdir, f"ft_{key}__{e}.png"))
            plt.close(fig)
    envs = list(data)
    fig, axs = plt.subplots(len(STATS), len(envs), figsize=(5.2 * len(envs), 3.0 * len(STATS)), dpi=110, squeeze=False)
    for j, e in enumerate(envs):
        for i, key in enumerate(STATS):
            lines(axs[i, j], e, key, legend=False)
        axs[0, j].set_title(ENV_TITLES.get(e, e), fontsize=10)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, marker="o", lw=2, label=lab) for lab, c in SERIES.values()]
    hs += [Line2D([], [], color=c, ls="--", lw=1, label=f"{lab} (rollout 0)") for lab, c in BASE.values()]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=len(hs), frameon=False, fontsize=9)
    fig.suptitle("expert → safety controller at the MC alarm, finetuned online on the same env: SimDist (dynamics "
                 "only, MPPI on M4) vs Q-learning (SAC on M4); eval 100 episodes, ± s.e.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(pdir, "ft_overview.png"))
    plt.close(fig)

    W = 20
    for e in envs:
        tr = data[e]["train"]
        if not tr:
            continue
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), dpi=130)
        for name in [n for n in SERIES if n in tr]:
            ep = tr[name]
            lab, c = SERIES[name]
            dt = float(ep["dt"])
            x = np.arange(1, len(ep["fell"]) + 1)
            sw = ep["switched"].astype(bool)
            f = np.where(sw, ep["fell_after_switch"], np.nan).astype(float)
            surv = np.where(sw, ep["m4_steps"] * dt, np.nan)

            def roll(v):
                return np.array([np.nanmean(v[max(0, t - W + 1):t + 1]) if np.isfinite(v[max(0, t - W + 1):t + 1]).any()
                                 else np.nan for t in range(len(v))])
            axs[0].plot(x, 100 * roll(f), color=c, lw=2, label=lab)
            axs[1].plot(x, roll(surv), color=c, lw=2, label=lab)
            axs[1].scatter(x, surv, color=c, s=6, alpha=0.3, lw=0)
            axs[2].plot(x, roll(ep["max_damage"].astype(float)), color=c, lw=2, label=lab)
            first = np.nonzero(np.asarray(ep["updates"]) > 0)[0]
            if len(first):
                for a in axs:
                    a.axvline(first[0] + 1, color=c, ls=":", lw=1)
        axs[0].set_ylabel(f"fall rate after switch (%, rolling {W})")
        axs[1].set_ylabel("safety controller time before contact / clip end (s)")
        axs[2].set_ylabel(f"max per-step damage (rolling {W})")
        for a in axs:
            a.set_xlabel("finetuning rollout")
            style(a)
        axs[0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{ENV_TITLES.get(e, e)}: online finetuning rollouts (dotted: first update)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"ft_learning_curve__{e}.png"))
        plt.close(fig)


def save(root, data):
    out = {"envs": np.array(list(data)), "stats": np.array(list(STATS)),
           "readme": "<env>__<series>__<stat>[k] mean / _se at finetune counts <env>__<series>__k (k = 0: the series' "
                     "baseline: pretrained dynamics for simdist, original M4 for ql<LS>); train__<env>__<series>__<key>"}
    md = ["# Online finetuning: SimDist (dynamics only, MPPI on M4) vs Q-learning (SAC on M4)\n",
          "expert → safety controller at the MC value alarm, finetuned and evaluated (100 episodes, seed 0) on the "
          "same env. k = 0: SimDist = MPPI on M4 with the pretrained dynamics; Q-learning = the original M4.\n"]
    for e, res in data.items():
        md.append(f"\n## {ENV_TITLES.get(e, e)}\n")
        md.append("| method | rollouts | " + " | ".join(STATS[k][0] for k in STATS) + " |")
        md.append("|---|---|" + "---|" * len(STATS))
        for name in [n for n in SERIES if n in res["series"] or (n == "simdist" and "simdist" in res["base"])]:
            k, _, _ = series(res, name, "fall_rate")
            out[f"{e}__{name}__k"] = k
            for key in list(STATS) + ["switch_rate", "switch_time", "torso_err"]:
                _, mu, se = series(res, name, key)
                out[f"{e}__{name}__{key}"], out[f"{e}__{name}__{key}_se"] = mu, se
            rows = dict(res["series"].get(name, {}))
            b = res["base"].get("simdist" if name == "simdist" else "ql")
            if b is not None:
                rows[0] = b
            for kk in sorted(rows):
                r = rows[kk]
                md.append(f"| {SERIES[name][0]} | {kk} | " + " | ".join(f"{r[s][0]:.2f} ± {r[s][1]:.2f}" for s in STATS) + " |")
        for name, ep in res["train"].items():
            for key, v in ep.items():
                out[f"train__{e}__{name}__{key}"] = v
    np.savez(os.path.join(root, "finetune_stats.npz"), **out)
    with open(os.path.join(root, "results.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def post_wandb(root, data, project="ladderman"):
    import wandb
    for e, res in data.items():
        d = os.path.join(root, e, "simdist")
        idf = os.path.join(d, "wandb_id.txt")
        if not os.path.exists(idf):
            continue
        run = wandb.init(project=project, id=open(idf).read().strip(), resume="allow", dir=d)
        run.define_metric("eval/finetune_episodes")
        run.define_metric("eval/*", step_metric="eval/finetune_episodes")
        ks, _, _ = series(res, "simdist", "fall_rate")
        for i, k in enumerate(ks):
            vals = {s: series(res, "simdist", s)[1][i] for s in list(STATS) + ["switch_rate", "switch_time"]}
            run.log({"eval/finetune_episodes": int(k), **{f"eval/{s}": v for s, v in vals.items()}})
        run.finish()
        print(f"[wandb] posted the evals of {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--qlearning", default=QL_DEFAULT)
    ap.add_argument("--envs", nargs="*", default=ENVS)
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    data = collect(a.root, a.qlearning if os.path.isdir(a.qlearning or "") else None, a.envs)
    if not data:
        print("no evals found")
        return
    save(a.root, data)
    plot(a.root, data)
    if a.wandb:
        post_wandb(a.root, data)


if __name__ == "__main__":
    main()
