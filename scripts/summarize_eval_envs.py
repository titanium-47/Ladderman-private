"""Collect the success rates written by scripts/eval_envs.sh into <root>/results.{json,md}.

    python scripts/summarize_eval_envs.py outputs/eval_envs/incl57.0_sp0.25
"""
import glob
import json
import os
import sys

import numpy as np


def load_summary(path):
    return json.loads(str(np.load(path, allow_pickle=False)["summary"]))


def main(root):
    rows = {}
    for env_dir in sorted(glob.glob(os.path.join(root, "*", ""))):
        env = os.path.basename(os.path.dirname(env_dir))
        row = {}
        for kind, name in (("stats", "rollout_stats.npz"), ("demos", "rollout.npz")):
            p = os.path.join(env_dir, name)
            if os.path.exists(p):
                row[kind] = load_summary(p)
        if row:
            rows[env] = row
    order = ["nominal", "shaky_rungs", "ladder_friction_drop", "rung_removal"]
    envs = sorted(rows, key=lambda e: (order.index(e) if e in order else len(order), e))

    def pct(x):
        return "-" if x is None or x != x else f"{100 * x:.1f}%"

    lines = [
        "| eval env | rollouts | success | success (still up at the event) | fell before event | spawn-ejected | demos (success) |",
        "|---|---|---|---|---|---|---|",
    ]
    for env in envs:
        st = rows[env].get("stats") or rows[env].get("demos")
        de = rows[env].get("demos")
        lines.append(
            f"| {env} | {st['num_rollouts']} | {pct(st['policy_success_rate'])} | "
            f"{pct(st.get('post_event_success_rate'))} | {pct(st.get('fell_before_event_rate'))} | "
            f"{pct(st['spawn_ejected_rate'])} | "
            + (f"{de['num_rollouts']} ({pct(de['policy_success_rate'])})" if de else "-") + " |"
        )
    expert = next(iter(rows.values()))
    expert = (expert.get("stats") or expert.get("demos"))
    md = (f"Expert `{expert['expert']}` (`{expert['checkpoint']}`), incl {expert['inclination_deg']} deg, "
          f"rung spacing {expert['rung_spacing']} m, with the expert's training randomization.\n\n"
          + "\n".join(lines)
          + "\n\nsuccess = ends next to the reference end pose without falling, excluding spawn-ejected rollouts. "
            "The 'still up at the event' column also drops rollouts that fell before the perturbation hit.\n")
    with open(os.path.join(root, "results.md"), "w") as f:
        f.write(md)
    with open(os.path.join(root, "results.json"), "w") as f:
        json.dump({e: {k: v for k, v in rows[e].items()} for e in envs}, f, indent=2)
    print(md)


if __name__ == "__main__":
    main(sys.argv[1])
