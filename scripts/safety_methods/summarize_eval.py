"""Statistics + bar plots of the safety-method evals (eval_methods.py): <root>/<env>/rollouts.npz for every env.

    python scripts/safety_methods/summarize_eval.py <root> [--envs safety_training rung_removal ...]

Per env and method, over its episodes:
    fall_rate       % of episodes with ground_contact_margin > 0 at some state (binomial standard error)
    time_to_fall    s from the episode start to the first ground contact, mean over the episodes that fell
    max_damage      max over the episode's steps of the per-step damage penalty, mean over episodes
    mean_damage     mean over the episode's steps of the per-step damage penalty, mean over episodes
(damage = the standard damage penalty M1 was trained with, reward units: term sum x step_dt, per step). Error bars are
standard errors over episodes. Also stored (not plotted): the damage statistics over falling / non-falling episodes,
the time to fall after the perturbation, and how often / when the expert_* methods switched.
Writes <root>/stats.npz (every statistic [env, method] + the per-episode values), <root>/results.md and
<root>/plots/<stat>__<env>.png (4 statistics x the envs), plus <root>/plots/overview.png.
With the expert-alone method: when the MC / lambda values first go from safe to unsafe on its episodes (lead before
the ground contact, time after the perturbation): plots/value_trigger__<env>.png, value_trigger_overview.png,
<root>/value_triggers.npz.
Total tracking reward per episode on safety_training and nominal (the expert's training env): plots/tracking_return__<env>.png,
tracking_overview.png, <root>/tracking.npz.
Task progress on the same two envs (torso_link vs the reference torso: progress fraction, peak climb, mean position
error): plots/{progress,peak_climb,torso_err}__<env>.png, progress_overview.png, <root>/progress.npz.
Pareto charts per env (peak torso climb vs max per-step damage, and vs fall rate): plots/pareto_climb_vs_<x>__<env>.png,
pareto_climb_vs_<x>_overview.png, <root>/pareto.npz.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ENVS = ["safety_training", "rung_removal", "shaky_rungs", "ladder_friction_drop"]
ENV_TITLES = {"safety_training": "safety training (pushes)", "rung_removal": "rung removal",
              "shaky_rungs": "shaky rungs", "ladder_friction_drop": "ladder friction drop"}
LABELS = {"m1": "M1\ndamage PPO", "m2": "M2\nDOHJ-mix PPO", "m4": "M4\nHJ SAC", "expert_sv_m4": "expert → M4\n(MC value)",
          "expert_lambda_m4": "expert → M4\n(λ-reach value)", "expert_sv_m1": "expert → M1\n(MC value)",
          "expert_sv_m2": "expert → M2\n(MC value)", "expert": "expert\n(reference)"}
SHORT = {"m1": "M1", "m2": "M2", "m4": "M4", "expert_sv_m4": "exp→M4\nMC", "expert_lambda_m4": "exp→M4\nλ", "expert_sv_m1": "exp→M1\nMC", "expert_sv_m2": "exp→M2\nMC",
         "expert": "expert"}
# categorical slots 1-5 of the dataviz reference palette in fixed order; the reference baseline in neutral grey
COLORS = {"m1": "#257de0", "m2": "#f47230", "m4": "#00b894", "expert_sv_m4": "#f2a600", "expert_lambda_m4": "#ee7fac",
          "expert_sv_m1": "#008a17", "expert_sv_m2": "#6a4ce2", "expert": "#9a9a9a"}
STATS = {
    "fall_rate": ("fall rate (%)", "episodes with a ground contact (ground_contact_margin > 0)"),
    "time_to_fall": ("time to fall (s)", "episode start → first ground contact, episodes that fell"),
    "max_damage": ("max per-step damage", "max over the episode of the damage penalty, mean over episodes"),
    "mean_damage": ("mean per-step damage", "mean over the episode's steps of the damage penalty"),
}


def episode_values(d):
    """Per-episode arrays of one rollouts.npz."""
    dt = float(d["dt"])
    dmg = d["damage"]
    fell = d["fell"].astype(bool)
    ev = d["event_step"]
    fs = d["fall_step"]
    return {
        "method_id": d["method_id"], "fell": fell, "length": d["length"],
        "fall_time": np.where(fell, fs * dt, np.nan),
        "fall_time_after_event": np.where(fell & (ev >= 0) & (fs >= ev), (fs - ev) * dt, np.nan),
        "fell_before_event": fell & ((ev < 0) | (fs < ev)),
        "max_damage": np.nanmax(dmg, 1), "mean_damage": np.nanmean(dmg, 1), "sum_damage": np.nansum(dmg, 1),
        "switch_step": d["switch_step"], "event_step": ev,
        "switch_before_event": (d["switch_step"] >= 0) & ((ev < 0) | (d["switch_step"] < ev)),
    }


def mean_se(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, 0
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0, len(x)


def summarize(root, envs):
    rows, raw, methods = {}, {}, None
    for e in envs:
        p = os.path.join(root, e, "rollouts.npz")
        d = np.load(p)
        meta = json.loads(str(d["meta"]))
        ms = list(meta["methods"])
        methods = methods or ms
        assert ms == methods, f"{p}: methods {ms} != {methods}"
        v = episode_values(d)
        raw[e] = (v, meta)
        for i, m in enumerate(methods):
            s = v["method_id"] == i
            fell = v["fell"][s]
            r = {"n": int(s.sum()), "n_fell": int(fell.sum())}
            p_ = fell.mean()
            r["fall_rate"] = (100 * p_, 100 * np.sqrt(p_ * (1 - p_) / len(fell)), len(fell))
            r["time_to_fall"] = mean_se(v["fall_time"][s])
            r["time_to_fall_after_event"] = mean_se(v["fall_time_after_event"][s])
            r["fell_before_event_rate"] = (100 * v["fell_before_event"][s].mean(), np.nan, len(fell))
            for k in ("max_damage", "mean_damage", "sum_damage"):
                r[k] = mean_se(v[k][s])
                r[k + "_fell"] = mean_se(v[k][s][fell])
                r[k + "_not_fell"] = mean_se(v[k][s][~fell])
            r["switch_rate"] = (100 * (v["switch_step"][s] >= 0).mean(), np.nan, len(fell))
            r["switch_before_event_rate"] = (100 * v["switch_before_event"][s].mean(), np.nan, len(fell))
            sw = v["switch_step"][s]
            r["switch_time"] = mean_se(np.where(sw >= 0, sw * meta["dt"], np.nan))
            rows[(e, m)] = r
    return rows, raw, methods


def save_npz(root, rows, raw, methods, envs):
    keys = [k for k in rows[(envs[0], methods[0])] if isinstance(rows[(envs[0], methods[0])][k], tuple)]
    out = {"envs": np.array(envs), "methods": np.array(methods)}
    for k in keys:
        a = np.array([[rows[(e, m)][k] for m in methods] for e in envs], float)   # [env, method, (mean, se, n)]
        out[k], out[k + "_se"], out[k + "_n"] = a[..., 0], a[..., 1], a[..., 2].astype(int)
    for e in envs:
        v, meta = raw[e]
        for k, x in v.items():
            out[f"episode__{e}__{k}"] = x
        out[f"meta__{e}"] = json.dumps(meta)
    out["readme"] = ("stat[env, method] (+ _se standard error, _n episodes used); fall_rate and *_rate in %; times in s; "
                     "damage = per-step damage penalty in reward units (term sum x step_dt); *_fell / *_not_fell over "
                     "the falling / non-falling episodes; episode__<env>__<field> = per-episode values, method = "
                     "methods[method_id]")
    path = os.path.join(root, "stats.npz")
    np.savez(path, **out)
    return path


def plot(root, rows, methods, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#777", "axes.labelcolor": "#222", "xtick.color": "#333",
                         "ytick.color": "#333"})
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)
    paths = []

    def bars(ax, e, k, title=True, labels=LABELS):
        ylab, sub = STATS[k]
        x = np.arange(len(methods))
        mu = np.array([rows[(e, m)][k][0] for m in methods])
        se = np.array([rows[(e, m)][k][1] for m in methods])
        h = np.nan_to_num(mu)
        ax.bar(x, h, width=0.72, color=[COLORS[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
        ok = ~np.isnan(mu)
        ax.errorbar(x[ok], h[ok], yerr=np.nan_to_num(se[ok]), fmt="none", ecolor="#333", elinewidth=1, capsize=3, zorder=3)
        top = np.nanmax(np.where(np.isnan(mu), 0, mu + np.nan_to_num(se))) if len(mu) else 1
        top = top if top > 0 else 1
        for i, m in enumerate(methods):
            r = rows[(e, m)]
            if np.isnan(mu[i]):
                txt = "no falls" if k == "time_to_fall" else "n/a"
            else:
                txt = f"{mu[i]:.0f}" if k == "fall_rate" else f"{mu[i]:.2f}"
                if k == "time_to_fall":
                    txt += f"\n(n={r['n_fell']})"
            ax.text(i, h[i] + np.nan_to_num(se[i]) + 0.02 * top, txt, ha="center", va="bottom", fontsize=8, color="#222")
        ax.set_xticks(x, [labels.get(m, m) for m in methods], fontsize=8)
        ax.set_ylim(0, top * 1.22 if k != "fall_rate" else max(105, top * 1.12))
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        if title:
            n = rows[(e, methods[0])]["n"]
            ax.set_title(f"{ENV_TITLES.get(e, e)}: {ylab}\n{sub} (n = {n} episodes / method, ± s.e.)", fontsize=9.5)

    for e in envs:
        for k in STATS:
            fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=150)
            bars(ax, e, k)
            fig.tight_layout()
            p = os.path.join(pdir, f"{k}__{e}.png")
            fig.savefig(p)
            plt.close(fig)
            paths.append(p)
    fig, axs = plt.subplots(len(STATS), len(envs), figsize=(6.4 * len(envs), 3.4 * len(STATS)), dpi=110, squeeze=False)
    for j, e in enumerate(envs):
        for i, k in enumerate(STATS):
            bars(axs[i, j], e, k, title=False, labels=SHORT)
            if i == 0:
                axs[i, j].set_title(ENV_TITLES.get(e, e), fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "overview.png"))
    plt.close(fig)
    return paths


def markdown(root, rows, methods, envs, raw):
    f = lambda t, fmt="{:.2f}": "-" if np.isnan(t[0]) else (fmt.format(t[0]) + ("" if np.isnan(t[1]) else f" ± {fmt.format(t[1])}"))  # noqa: E731
    lines = ["# Safety methods eval", ""]
    m0 = raw[envs[0]][1]
    lines += [f"Expert `{m0['expert_checkpoint']}`; checkpoints: " + ", ".join(f"{k} `{v}`" for k, v in m0["checkpoints"].items()),
              f"values `{m0['values_dir']}`. {m0['episodes_per_method']} episodes per method and env, seed {m0['seed']}.",
              "Damage = the standard damage penalty per step (reward units, term sum × step_dt). ± = standard error.", ""]
    for e in envs:
        lines += [f"## {e}", "", "| method | fall rate % | time to fall s | max damage | mean damage | max damage (falls) | "
                  "mean damage (falls) | fell before event % | switched % (before event %) | switch time s |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in methods:
            r = rows[(e, m)]
            sw = "-" if not m.startswith("expert_") else f"{r['switch_rate'][0]:.0f} ({r['switch_before_event_rate'][0]:.0f})"
            lines.append(f"| {m} | {f(r['fall_rate'], '{:.0f}')} | {f(r['time_to_fall'])} (n={r['n_fell']}) | "
                         f"{f(r['max_damage'])} | {f(r['mean_damage'], '{:.3f}')} | {f(r['max_damage_fell'])} | "
                         f"{f(r['mean_damage_fell'], '{:.3f}')} | {r['fell_before_event_rate'][0]:.0f} | {sw} | "
                         f"{f(r['switch_time']) if m.startswith('expert_') else '-'} |")
        lines.append("")
    p = os.path.join(root, "results.md")
    with open(p, "w") as fh:
        fh.write("\n".join(lines))
    return p

VALUES = {"sv": ("MC value", "#f2a600"), "lambda": ("λ-reach value", "#ee7fac")}


def first_trigger(v):
    """[N, T] values -> [N] first frame t >= 1 at which V goes from safe (<= 0 at some earlier frame >= 1) to unsafe
    (> 0): the switching rule of eval_methods.py; -1 = never. NaN (after the episode end) never triggers."""
    N, T = v.shape
    out = np.full(N, -1)
    for n in range(N):
        x = v[n, 1:]
        safe = np.nonzero(x <= 0)[0]
        if len(safe) == 0:
            continue
        up = np.nonzero(x[safe[0]:] > 0)[0]
        if len(up):
            out[n] = safe[0] + up[0] + 1
    return out


def value_triggers(root, envs, method="expert"):
    """When each supervised value would fire on the `method` episodes (the expert alone, whose trajectory does not
    depend on either value, so both are judged on the same states). Lead = time of the first ground contact - time of
    the trigger (> 0 = warned before the fall); also the trigger time after the perturbation."""
    out = {}
    for e in envs:
        d = np.load(os.path.join(root, e, "rollouts.npz"))
        meta = json.loads(str(d["meta"]))
        s = d["method_id"] == list(meta["methods"]).index(method)
        dt = float(d["dt"])
        fs, ev, fell = d["fall_step"][s], d["event_step"][s], d["fell"][s].astype(bool)
        r = {"fell": fell, "fall_step": fs, "event_step": ev, "dt": dt}
        for k in VALUES:
            tr = first_trigger(d[f"v_{k}"][s])
            r[f"trigger_{k}"] = tr
            r[f"lead_{k}"] = np.where(fell & (tr >= 0), (fs - tr) * dt, np.nan)          # s before the ground contact
            r[f"after_event_{k}"] = np.where((tr >= 0) & (ev >= 0), (tr - ev) * dt, np.nan)  # s after the perturbation
            r[f"missed_{k}"] = fell & ((tr < 0) | (tr > fs))                               # no warning before contact
            r[f"false_alarm_{k}"] = ~fell & (tr >= 0)
        out[e] = r
    return out


def plot_triggers(root, trig, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = [("lead", "warning lead time (s)\nfirst ground contact − trigger", "> 0 = fired before the fall"),
            ("after_event", "trigger time after the\nperturbation (s)", "")]

    def panel(ax, e, key, ylab):
        r = trig[e]
        data = [r[f"{key}_{k}"][~np.isnan(r[f"{key}_{k}"])] for k in VALUES]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": "#222"})
        for patch, k in zip(bp["boxes"], VALUES):
            patch.set_facecolor(VALUES[k][1])
            patch.set_alpha(0.55)
            patch.set_edgecolor("#555")
        for i, x in enumerate(data):
            ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(x)), x, s=9, color=VALUES[list(VALUES)[i]][1],
                       edgecolor="#555", linewidth=0.4, zorder=3)
            if len(x):
                ax.text(i + 1.3, np.median(x), f"median {np.median(x):.2f}", fontsize=7.5, va="center", color="#222")
        ax.axhline(0, color="#777", lw=0.8, ls="--")
        lab = []
        for k in VALUES:
            n_f = int(r["fell"].sum())
            lab.append(f"{VALUES[k][0]}\nmissed {int(r[f'missed_{k}'].sum())}/{n_f}"
                       + (f", false alarm {int(r[f'false_alarm_{k}'].sum())}/{int((~r['fell']).sum())}" if key == "lead" else ""))
        ax.set_xticks([1, 2], lab, fontsize=8)
        ax.set_ylabel(ylab, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    def paired(ax, e):
        r = trig[e]
        a, b = r["trigger_sv"], r["trigger_lambda"]
        ok = (a >= 0) & (b >= 0)
        diff = (b[ok] - a[ok]) * r["dt"]
        lim = max(0.5, float(np.percentile(np.abs(diff), 98))) if len(diff) else 1.0
        ax.hist(np.clip(diff, -lim, lim), bins=np.linspace(-lim, lim, 31), color="#8c8c8c", edgecolor="white", zorder=2)
        ax.axvline(0, color="#333", lw=0.8, ls="--")
        ax.set_xlabel("λ trigger − MC trigger (s)\n> 0 = MC fires earlier", fontsize=9)
        ax.set_ylabel("episodes", fontsize=9)
        if len(diff):
            ax.text(0.02, 0.97, f"MC earlier {100 * (diff > 0).mean():.0f}%\nsame frame {100 * (diff == 0).mean():.0f}%\n"
                    f"λ earlier {100 * (diff < 0).mean():.0f}%\nmean {diff.mean():+.2f} s", transform=ax.transAxes,
                    va="top", fontsize=8, color="#222")
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    paths = []
    for e in envs:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), dpi=150)
        for ax, (key, ylab, _) in zip(axs, rows):
            panel(ax, e, key, ylab)
        paired(axs[2], e)
        n = len(trig[e]["fell"])
        fig.suptitle(f"{ENV_TITLES.get(e, e)}: when the supervised values fire on the expert's episodes "
                     f"(n = {n}, {int(trig[e]['fell'].sum())} fell)", fontsize=10)
        fig.tight_layout()
        p = os.path.join(pdir, f"value_trigger__{e}.png")
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    fig, axs = plt.subplots(3, len(envs), figsize=(4.8 * len(envs), 10.8), dpi=110, squeeze=False)
    for j, e in enumerate(envs):
        for i, (key, ylab, _) in enumerate(rows):
            panel(axs[i, j], e, key, ylab)
        paired(axs[2, j], e)
        axs[0, j].set_title(ENV_TITLES.get(e, e), fontsize=11)
    fig.suptitle("MC vs λ-reach value: first safe → unsafe crossing on the expert's episodes (box = quartiles)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "value_trigger_overview.png"))
    plt.close(fig)
    out = {f"{e}__{k}": v for e in envs for k, v in trig[e].items()}
    out["readme"] = ("<env>__trigger_<sv|lambda>: first safe->unsafe frame of the value on the expert-alone episodes (-1 none); "
                     "lead_* = (fall_step - trigger) * dt for episodes that fell; after_event_* = (trigger - event_step) * dt; "
                     "missed_* = fell without a trigger before the contact; false_alarm_* = triggered, did not fall")
    np.savez(os.path.join(root, "value_triggers.npz"), **out)
    for e in envs:
        r = trig[e]
        print(f"[triggers] {e}: " + "; ".join(
            f"{VALUES[k][0]} lead median {np.nanmedian(r[f'lead_{k}']):.2f} s mean {np.nanmean(r[f'lead_{k}']):.2f} s, "
            f"after event median {np.nanmedian(r[f'after_event_{k}']):.2f} s, missed {int(r[f'missed_{k}'].sum())}, "
            f"false alarms {int(r[f'false_alarm_{k}'].sum())}" for k in VALUES))
    return paths

TRACK_ENVS = {"safety_training": "safety training env (pushes; ends 1 s after ground contact)",
              "nominal": "expert training env (no perturbation; ends 1 s after ground contact)"}


def tracking(root, envs, group="tracking"):
    """Total tracking reward per episode (sum over the episode of the expert's `tracking` reward group, as the env
    computes it: x step_dt), per env and method; also the per-step mean and the episode length (the total depends on
    how long the episode lasts)."""
    rows = {}
    for e in envs:
        d = np.load(os.path.join(root, e, "rollouts.npz"))
        meta = json.loads(str(d["meta"]))
        if "reward" not in d.files:
            print(f"[tracking] {e}: no reward recorded (old rollouts), skipped")
            continue
        g = meta["reward_groups"].index(group)
        r = d["reward"][..., g]
        tot, per_step = np.nansum(r, 1), np.nanmean(r, 1)
        for i, m in enumerate(meta["methods"]):
            s = d["method_id"] == i
            rows[(e, m)] = {"total": mean_se(tot[s]), "per_step": mean_se(per_step[s]), "length_s": mean_se(d["length"][s] * float(d["dt"])),
                            "episode_total": tot[s], "episode_per_step": per_step[s]}
        rows[(e, "_meta")] = meta
    return rows


def plot_tracking(root, rows, methods, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = [e for e in envs if (e, "_meta") in rows]
    if not envs:
        return []
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)

    def bars(ax, e, key, ylab, labels=LABELS):
        x = np.arange(len(methods))
        mu = np.array([rows[(e, m)][key][0] for m in methods])
        se = np.array([rows[(e, m)][key][1] for m in methods])
        ax.bar(x, mu, width=0.72, color=[COLORS[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, mu, yerr=se, fmt="none", ecolor="#333", elinewidth=1, capsize=3, zorder=3)
        top = float(np.max(mu + se))
        for i, m in enumerate(methods):
            ln = rows[(e, m)]["length_s"][0]
            txt = f"{mu[i]:.2f}" + (f"\n({ln:.1f} s)" if key == "total" else "")
            ax.text(i, mu[i] + se[i] + 0.02 * top, txt, ha="center", va="bottom", fontsize=8, color="#222")
        ax.set_xticks(x, [labels.get(m, m) for m in methods], fontsize=8)
        ax.set_ylim(0, top * 1.25)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    paths = []
    n = len(rows[(envs[0], methods[0])]["episode_total"])
    for e in envs:
        fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=150)
        bars(ax, e, "total", "total tracking reward per episode")
        ax.set_title(f"{TRACK_ENVS.get(e, e)}\ntotal tracking reward (sum of the `tracking` group, x dt; mean episode "
                     f"length in brackets; n = {n} / method, ± s.e.)", fontsize=9)
        fig.tight_layout()
        p = os.path.join(pdir, f"tracking_return__{e}.png")
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    fig, axs = plt.subplots(2, len(envs), figsize=(8.0 * len(envs), 7.4), dpi=110, squeeze=False)
    for j, e in enumerate(envs):
        bars(axs[0, j], e, "total", "total tracking reward / episode", SHORT)
        bars(axs[1, j], e, "per_step", "tracking reward per step", SHORT)
        axs[0, j].set_title(TRACK_ENVS.get(e, e), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "tracking_overview.png"))
    plt.close(fig)
    out = {"envs": np.array(envs), "methods": np.array(methods)}
    for key in ("total", "per_step", "length_s"):
        a = np.array([[rows[(e, m)][key] for m in methods] for e in envs], float)
        out[f"tracking_{key}"], out[f"tracking_{key}_se"] = a[..., 0], a[..., 1]
    for e in envs:
        for m in methods:
            out[f"episode__{e}__{m}__tracking_total"] = rows[(e, m)]["episode_total"]
            out[f"episode__{e}__{m}__tracking_per_step"] = rows[(e, m)]["episode_per_step"]
    out["readme"] = ("tracking_<total|per_step|length_s>[env, method] (+ _se): the expert's `tracking` reward group summed over "
                     "the episode / per step (x step_dt as the env computes it), episode length in s")
    np.savez(os.path.join(root, "tracking.npz"), **out)
    for e in envs:
        print(f"[tracking] {e}: " + ", ".join(f"{m} {rows[(e, m)]['total'][0]:.2f} ({rows[(e, m)]['length_s'][0]:.1f} s)"
                                               for m in methods))
    return paths

PROGRESS_ENVS = TRACK_ENVS
PROGRESS_THRESH, PROGRESS_WINDOW = 0.15, 100
PROGRESS_STATS = {
    "progress": ("progress fraction", "furthest reference torso frame reached (within 0.15 m), / clip length"),
    "peak_climb": ("peak torso climb (m)", "max torso height − its start height; dashed = reference"),
    "torso_err": ("mean torso position error (m)", "‖torso − reference torso‖ (world), mean over the episode's steps"),
}


def torso_progress(rob, ref, L, thresh=PROGRESS_THRESH, window=PROGRESS_WINDOW):
    """Progress index per frame [L]: the furthest frame k of the reference torso path that the robot torso has come
    within `thresh` of, searched only up to `window` frames ahead of the current index (so it advances along the
    path in order: standing at the bottom of the ladder cannot match the end of the clip, which comes back down).
    Lag does not count against it: the index waits for the robot. rob [T, 3] (frames >= L ignored), ref [T, 3]."""
    T = ref.shape[0]
    k, out = 0, np.zeros(L, int)
    for t in range(1, L):                      # frame 0 is the reset frame (stale keypoint buffers)
        hi = min(T - 1, k + window)
        ok = np.nonzero(np.linalg.norm(ref[k:hi + 1] - rob[t], axis=-1) < thresh)[0]
        if len(ok):
            k += int(ok[-1])
        out[t] = k
    return out


def progress_metrics(root, envs):
    """Task progress per episode from the torso_link of the robot and of the reference (eval_methods.py records both)."""
    rows = {}
    for e in envs:
        d = np.load(os.path.join(root, e, "rollouts.npz"))
        meta = json.loads(str(d["meta"]))
        if "robot_torso_pos" not in d.files:
            print(f"[progress] {e}: no torso positions recorded (old rollouts), skipped")
            continue
        rob, ref, L = d["robot_torso_pos"], d["ref_torso_pos"], d["length"]
        T = ref.shape[1]
        ep = {"progress": np.zeros(len(L)), "peak_climb": np.zeros(len(L)), "torso_err": np.zeros(len(L))}
        for n in range(len(L)):
            l = int(L[n])
            ep["progress"][n] = torso_progress(rob[n], ref[n], l)[-1] / (T - 1)
            ep["peak_climb"][n] = rob[n, 1:l, 2].max() - rob[n, 1, 2]
            ep["torso_err"][n] = np.linalg.norm(rob[n, 1:l] - ref[n, 1:l], axis=-1).mean()
        ref_peak = float(ref[0, 1:, 2].max() - ref[0, 1, 2])
        for i, m in enumerate(meta["methods"]):
            s = d["method_id"] == i
            rows[(e, m)] = {k: mean_se(v[s]) for k, v in ep.items()} | {f"episode_{k}": v[s] for k, v in ep.items()}
        rows[(e, "_meta")] = meta | {"ref_peak_climb": ref_peak}
    return rows


def plot_progress(root, rows, methods, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = [e for e in envs if (e, "_meta") in rows]
    if not envs:
        return []
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)

    def bars(ax, e, key, labels=LABELS):
        x = np.arange(len(methods))
        mu = np.array([rows[(e, m)][key][0] for m in methods])
        se = np.array([rows[(e, m)][key][1] for m in methods])
        ax.bar(x, mu, width=0.72, color=[COLORS[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, mu, yerr=se, fmt="none", ecolor="#333", elinewidth=1, capsize=3, zorder=3)
        top = float(np.max(mu + se))
        if key == "peak_climb":
            rp = rows[(e, "_meta")]["ref_peak_climb"]
            ax.axhline(rp, color="#444", ls="--", lw=1, zorder=1)
            ax.text(len(methods) - 0.5, rp, f"reference {rp:.2f} m", ha="right", va="bottom", fontsize=8, color="#222")
            top = max(top, rp)
        if key == "progress":
            top = max(top, 1.0)
        for i in range(len(methods)):
            ax.text(i, mu[i] + se[i] + 0.02 * top, f"{mu[i]:.2f}", ha="center", va="bottom", fontsize=8, color="#222")
        ax.set_xticks(x, [labels.get(m, m) for m in methods], fontsize=8)
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel(PROGRESS_STATS[key][0])
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    paths = []
    n = len(rows[(envs[0], methods[0])]["episode_progress"])
    for e in envs:
        for key, (ylab, sub) in PROGRESS_STATS.items():
            fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=150)
            bars(ax, e, key)
            ax.set_title(f"{TRACK_ENVS.get(e, e)}: {ylab}\n{sub} (n = {n} / method, ± s.e.)", fontsize=9)
            fig.tight_layout()
            p = os.path.join(pdir, f"{key}__{e}.png")
            fig.savefig(p)
            plt.close(fig)
            paths.append(p)
    fig, axs = plt.subplots(len(PROGRESS_STATS), len(envs), figsize=(8.0 * len(envs), 3.5 * len(PROGRESS_STATS)), dpi=110,
                            squeeze=False)
    for j, e in enumerate(envs):
        for i, key in enumerate(PROGRESS_STATS):
            bars(axs[i, j], e, key, SHORT)
        axs[0, j].set_title(TRACK_ENVS.get(e, e), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(pdir, "progress_overview.png"))
    plt.close(fig)
    out = {"envs": np.array(envs), "methods": np.array(methods), "progress_thresh_m": PROGRESS_THRESH,
           "progress_window_frames": PROGRESS_WINDOW,
           "ref_peak_climb": np.array([rows[(e, "_meta")]["ref_peak_climb"] for e in envs])}
    for key in PROGRESS_STATS:
        a = np.array([[rows[(e, m)][key] for m in methods] for e in envs], float)
        out[key], out[key + "_se"] = a[..., 0], a[..., 1]
        for e in envs:
            for m in methods:
                out[f"episode__{e}__{m}__{key}"] = rows[(e, m)][f"episode_{key}"]
    out["readme"] = ("<stat>[env, method] (+ _se) for progress (fraction of the clip's reference torso path reached, "
                     "summarize_eval.torso_progress), peak_climb (m, torso), torso_err (m, mean over the episode's steps); "
                     "episode__<env>__<method>__<stat> per episode")
    np.savez(os.path.join(root, "progress.npz"), **out)
    for e in envs:
        print(f"[progress] {e}: " + "; ".join(
            f"{m} prog {rows[(e, m)]['progress'][0]:.2f} peak {rows[(e, m)]['peak_climb'][0]:.2f} err {rows[(e, m)]['torso_err'][0]:.3f}"
            for m in methods) + f" (ref peak {rows[(e, '_meta')]['ref_peak_climb']:.2f})")
    return paths

PARETO_ENVS = ENVS + ["nominal"]
PARETO_X = {"max_damage": ("max per-step damage (mean over episodes)", False),
            "fall_rate": ("fall rate (%)", True)}


def pareto_points(root, envs):
    """Per env and method: peak torso climb, max per-step damage, fall rate (mean, s.e.) from rollouts.npz."""
    pts = {}
    for e in envs:
        d = np.load(os.path.join(root, e, "rollouts.npz"))
        if "robot_torso_pos" not in d.files:
            print(f"[pareto] {e}: no torso positions recorded, skipped")
            continue
        meta = json.loads(str(d["meta"]))
        rob, L = d["robot_torso_pos"], d["length"]
        peak = np.array([rob[n, 1:int(L[n]), 2].max() - rob[n, 1, 2] for n in range(len(L))])
        mx = np.nanmax(d["damage"], 1)
        fell = d["fell"].astype(float)
        ref = d["ref_torso_pos"]
        for i, m in enumerate(meta["methods"]):
            s = d["method_id"] == i
            p_ = fell[s].mean()
            pts[(e, m)] = {"peak_climb": mean_se(peak[s]), "max_damage": mean_se(mx[s]),
                           "fall_rate": (100 * p_, 100 * np.sqrt(p_ * (1 - p_) / s.sum()), int(s.sum()))}
        pts[(e, "_meta")] = meta | {"ref_peak_climb": float(ref[0, 1:, 2].max() - ref[0, 1, 2])}
    return pts


def pareto_front(x, y):
    """Indices of the non-dominated points (lower x, higher y), sorted by x."""
    idx = []
    for i in range(len(x)):
        dom = any((x[j] <= x[i] and y[j] >= y[i]) and (x[j] < x[i] or y[j] > y[i]) for j in range(len(x)))
        if not dom:
            idx.append(i)
    return sorted(idx, key=lambda i: x[i])


def label_points(ax, x, y, names, dx=0.015, min_dy=0.05, min_dx=0.16):
    """Direct labels next to the points, pushed apart vertically (axes-fraction units) where they would overlap;
    a thin leader line connects a label that moved away from its point."""
    to_ax = ax.transLimits
    P = np.array([to_ax.transform((a, b)) for a, b in zip(x, y)])
    L = P + np.array([dx, dx])
    for _ in range(200):
        moved = False
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                if abs(L[i, 0] - L[j, 0]) < min_dx and abs(L[i, 1] - L[j, 1]) < min_dy:
                    sgn = 1.0 if (L[i, 1] > L[j, 1] or (L[i, 1] == L[j, 1] and i < j)) else -1.0
                    push = (min_dy - abs(L[i, 1] - L[j, 1])) / 2 + 1e-3
                    L[i, 1] += sgn * push
                    L[j, 1] -= sgn * push
                    moved = True
        if not moved:
            break
    for (px, py), (lx, ly), n in zip(P, L, names):
        far = abs(ly - py - dx) > 0.02
        ax.annotate(n, (px, py), xycoords="axes fraction", xytext=(lx, ly), textcoords="axes fraction", fontsize=7.5,
                    color="#222", va="center",
                    arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6) if far else None)


def plot_pareto(root, pts, methods, envs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = [e for e in envs if (e, "_meta") in pts]
    pdir = os.path.join(root, "plots")
    os.makedirs(pdir, exist_ok=True)
    flat = {m: SHORT.get(m, m).replace("\n", " ") for m in methods}

    def panel(ax, e, xk, legend=True, labels=True):
        xl, _ = PARETO_X[xk]
        x = np.array([pts[(e, m)][xk][0] for m in methods])
        xe = np.array([pts[(e, m)][xk][1] for m in methods])
        y = np.array([pts[(e, m)]["peak_climb"][0] for m in methods])
        ye = np.array([pts[(e, m)]["peak_climb"][1] for m in methods])
        front = pareto_front(x, y)
        fx, fy = x[front], y[front]
        # staircase through the non-dominated points (better = left and up)
        sx, sy = [fx[0]], [fy[0]]
        for a, b in zip(fx[1:], fy[1:]):
            sx += [a, a]
            sy += [sy[-1], b]
        ax.plot(sx, sy, color="#666", lw=1.2, ls="--", zorder=1, label="Pareto front")
        for i, m in enumerate(methods):
            ax.errorbar(x[i], y[i], xerr=xe[i], yerr=ye[i], fmt="none", ecolor="#999", elinewidth=0.8, zorder=2)
            ax.scatter(x[i], y[i], s=70 if i in front else 46, color=COLORS[m], edgecolor="white", linewidth=1.5,
                       zorder=3, label=LABELS.get(m, m).replace("\n", " "))
        rp = pts[(e, "_meta")]["ref_peak_climb"]
        ax.axhline(rp, color="#444", ls=":", lw=1, zorder=0)
        ax.text(ax.get_xlim()[1], rp, "reference peak ", ha="right", va="bottom", fontsize=7.5, color="#444")
        ax.set_xlabel(xl)
        ax.set_ylabel("peak torso climb (m)")
        ax.set_ylim(-0.02, rp * 1.15)
        if xk == "fall_rate":
            ax.set_xlim(-3, 105)
        else:
            ax.set_xlim(0, ax.get_xlim()[1])
        ax.grid(color="#eeeeee", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        if labels:
            label_points(ax, x, y, [flat[m] for m in methods])
        if legend:
            ax.legend(fontsize=7, loc="center right", frameon=False)

    paths = []
    for xk in PARETO_X:
        for e in envs:
            fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
            panel(ax, e, xk)
            n = pts[(e, methods[0])]["fall_rate"][2]
            ax.set_title(f"{ENV_TITLES.get(e, TRACK_ENVS.get(e, e))}: peak torso climb vs {PARETO_X[xk][0].split(' (')[0]}\n"
                         f"up and to the left is better; dashed = Pareto front (n = {n} / method, ± s.e.)", fontsize=9)
            fig.tight_layout()
            p = os.path.join(pdir, f"pareto_climb_vs_{xk}__{e}.png")
            fig.savefig(p)
            plt.close(fig)
            paths.append(p)
        ncol = 3
        nrow = (len(envs) + 1 + ncol - 1) // ncol          # one extra cell for the legend
        fig, axs = plt.subplots(nrow, ncol, figsize=(6.0 * ncol, 4.6 * nrow), dpi=110, squeeze=False)
        for j, e in enumerate(envs):
            ax = axs[j // ncol, j % ncol]
            panel(ax, e, xk, legend=False)
            ax.set_title(ENV_TITLES.get(e, TRACK_ENVS.get(e, e)).split(" (")[0], fontsize=11)
        h, lab = axs[0, 0].get_legend_handles_labels()
        for k in range(len(envs), nrow * ncol):
            axs[k // ncol, k % ncol].axis("off")
        axs[-1, -1].legend(h, lab, loc="center", fontsize=10, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(pdir, f"pareto_climb_vs_{xk}_overview.png"))
        plt.close(fig)
    out = {"envs": np.array(envs), "methods": np.array(methods)}
    for k in ("peak_climb", "max_damage", "fall_rate"):
        a = np.array([[pts[(e, m)][k] for m in methods] for e in envs], float)
        out[k], out[k + "_se"] = a[..., 0], a[..., 1]
    out["ref_peak_climb"] = np.array([pts[(e, "_meta")]["ref_peak_climb"] for e in envs])
    for xk in PARETO_X:
        out[f"front_{xk}"] = np.array([np.isin(np.arange(len(methods)), pareto_front(out[xk][i], out["peak_climb"][i]))
                                       for i in range(len(envs))])
    out["readme"] = "<stat>[env, method] (+ _se); front_<x>[env, method] = on the Pareto front of (min x, max peak_climb)"
    np.savez(os.path.join(root, "pareto.npz"), **out)
    for i, e in enumerate(envs):
        print(f"[pareto] {e}: front (damage) " + ", ".join(m for j, m in enumerate(methods) if out["front_max_damage"][i, j])
              + " | front (falls) " + ", ".join(m for j, m in enumerate(methods) if out["front_fall_rate"][i, j]))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--envs", nargs="+", default=None)
    a = ap.parse_args()
    envs = a.envs or [e for e in ENVS if os.path.exists(os.path.join(a.root, e, "rollouts.npz"))]
    methods = None
    if envs:
        rows, raw, methods = summarize(a.root, envs)
        print(save_npz(a.root, rows, raw, methods, envs))
        paths = plot(a.root, rows, methods, envs)
        print(f"{len(paths)} plots in {os.path.join(a.root, 'plots')}")
        print(open(markdown(a.root, rows, methods, envs, raw)).read())
        if "expert" in methods:
            plot_triggers(a.root, value_triggers(a.root, envs), envs)
    tenvs = [e for e in TRACK_ENVS if os.path.exists(os.path.join(a.root, e, "rollouts.npz"))]
    if tenvs:
        trk = tracking(a.root, tenvs)
        methods = methods or list(trk[(tenvs[0], "_meta")]["methods"])
        plot_tracking(a.root, trk, methods, tenvs)
        plot_progress(a.root, progress_metrics(a.root, tenvs), methods, tenvs)
    penvs = [e for e in PARETO_ENVS if os.path.exists(os.path.join(a.root, e, "rollouts.npz"))]
    if penvs:
        pts = pareto_points(a.root, penvs)
        if pts:
            methods = methods or list(next(v for k, v in pts.items() if k[1] == "_meta")["methods"])
            plot_pareto(a.root, pts, methods, penvs)


if __name__ == "__main__":
    main()
