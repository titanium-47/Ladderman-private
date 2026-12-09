#!/usr/bin/env bash
# Record rollouts of every teacher in a directory, for scripts/viser_teachers.py.
#
#   bash scripts/record_teachers.sh                                        # outputs/teachers/paper12, 32 rollouts each
#   ROOT=outputs/teachers/paper12 NUM_ENVS=64 bash scripts/record_teachers.sh
#   SKIP_DONE=1 bash scripts/record_teachers.sh                            # only experts without rollout.npz
#   bash scripts/record_teachers.sh -- nominal_ladder=true                 # extra Hydra overrides after "--"
#
# One process per expert (Isaac Sim cannot rebuild the env in-process). Writes <expert>/rollout.npz and
# prints a success-rate table at the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="${ROOT:-outputs/teachers/paper12}"
NUM_ENVS="${NUM_ENVS:-32}"
[[ "${1:-}" == "--" ]] && shift
ROOT="$(realpath "$ROOT")"

for d in "$ROOT"/*/; do
    [[ -f "$d/cfg.yaml" ]] || continue
    if ! compgen -G "$d/checkpoints/checkpoint_*.pt" > /dev/null; then
        echo "=== skipping $(basename "$d"): no checkpoint ==="; continue
    fi
    if [[ -n "${SKIP_DONE:-}" && -f "$d/rollout.npz" ]]; then
        echo "=== skipping $(basename "$d"): rollout.npz exists ==="; continue
    fi
    echo "=== recording $(basename "$d") ==="
    python scripts/record_rollout.py expert_dir="$d" task.num_envs="$NUM_ENVS" "$@" || echo "!!! $(basename "$d") failed"
done

python - "$ROOT" "${OUT_NAME:-rollout.npz}" <<'PY'
import glob, json, os, sys
import numpy as np
name = sys.argv[2]
print(f"\n{name}: success/fell exclude spawn-ejected episodes (robot kicked in the first sim step)")
print(f"{'expert':18s} {'success':>8s} {'fell':>6s} {'ejected':>8s} {'raw succ':>9s} {'kp err':>7s}")
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", name))):
    d = np.load(p)
    s = json.loads(str(d["summary"]))
    ej = d["spawn_ejected"] if "spawn_ejected" in d.files else \
        np.linalg.norm(d["robot_root_pos"][:, 0] - d["ref_root_pos"][:, 0], axis=-1) > 0.05
    ok = ~ej
    kp = np.median(d["keypoint_err"][ok]) if ok.any() else float("nan")
    print(f"{s['expert']:18s} {d['success'][ok].mean()*100:7.0f}% {d['fell'][ok].mean()*100:5.0f}% "
          f"{ej.mean()*100:7.0f}% {s['success_rate']*100:8.0f}% {kp*100:5.1f}cm")
PY
