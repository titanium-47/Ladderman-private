#!/usr/bin/env bash
# Evaluate one expert on the eval envs (cfg/task/eval/*.yaml) and write viser demos + success rates.
#
#   bash scripts/eval_envs.sh outputs/teachers/paper12/incl57.0_sp0.25 [out_root]
#
# Per env, <out_root>/<env>/ gets:
#   rollout.npz        DEMOS rollouts for scripts/viser_teachers.py --root <out_root>
#   rollout_stats.npz  summary of STATS rollouts (no trajectories saved), used for the success rates
# then scripts/summarize_eval_envs.py writes <out_root>/results.{json,md}.
# Env vars: ENVS (default: nominal shaky_rungs ladder_friction_drop rung_removal), DEMOS (20), STATS (200), SEED (0).
set -euo pipefail
EXPERT=${1:?usage: eval_envs.sh <expert_dir> [out_root]}
NAME=$(basename "$EXPERT")
OUT=${2:-outputs/eval_envs/$NAME}
ENVS=${ENVS:-"nominal shaky_rungs ladder_friction_drop rung_removal"}
DEMOS=${DEMOS:-20}
STATS=${STATS:-200}
SEED=${SEED:-0}
PY=${PY:-python}
mkdir -p "$OUT"
for env in $ENVS; do
  echo "== $env"
  $PY scripts/record_rollout.py expert_dir="$EXPERT" eval_env="$env" out_dir="$OUT/$env" \
      task.num_envs="$DEMOS" seed="$SEED" out_name=rollout.npz
  if [ "$STATS" -gt 0 ]; then
    $PY scripts/record_rollout.py expert_dir="$EXPERT" eval_env="$env" out_dir="$OUT/$env" \
        task.num_envs="$STATS" seed=$((SEED + 1)) out_name=rollout_stats.npz save_rollouts=0
  fi
done
$PY scripts/summarize_eval_envs.py "$OUT"
