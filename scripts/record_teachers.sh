#!/usr/bin/env bash
# Record rollouts of every teacher in a directory, for scripts/viser_teachers.py.
#
#   bash scripts/record_teachers.sh                                        # outputs/teachers/paper12, 32 rollouts each
#   ROOT=outputs/teachers/paper12 NUM_ENVS=64 bash scripts/record_teachers.sh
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
    echo "=== recording $(basename "$d") ==="
    python scripts/record_rollout.py expert_dir="$d" task.num_envs="$NUM_ENVS" "$@"
done

python - "$ROOT" <<'PY'
import glob, json, os, sys
import numpy as np
print(f"\n{'expert':18s} {'success':>8s} {'fell':>6s} {'complete':>9s} {'kp err':>7s}")
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "rollout.npz"))):
    s = json.loads(str(np.load(p)["summary"]))
    print(f"{s['expert']:18s} {s['success_rate']*100:7.0f}% {s['fall_rate']*100:5.0f}% "
          f"{s['completion_rate']*100:8.0f}% {s['mean_keypoint_err_m']*100:5.1f}cm")
PY
