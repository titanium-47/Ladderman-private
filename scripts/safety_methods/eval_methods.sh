#!/usr/bin/env bash
# Evaluate the safety methods on the safety_training env and the eval envs, then the statistics and bar plots.
#
#   CKPT=outputs/safety_methods/incl57.0_sp0.25 bash scripts/safety_methods/eval_methods.sh [out_root]
#
# CKPT holds m1/<checkpoint>.pt, m2/<checkpoint>.pt, m4/<checkpoint>.pt (the newest file of each dir is used unless
# M1 / M2 / M4 are set) and values/value_{sv,lambda}.pt. Per env: <out_root>/<env>/rollouts.npz
# (scripts/safety_methods/eval_methods.py), then scripts/safety_methods/summarize_eval.py writes <out_root>/stats.npz,
# results.md and plots/. View the rollouts with scripts/safety_methods/viser_eval.py --root <out_root>.
# Env vars: ENVS, EPISODES (100 per method), METHODS (hydra list), SEED (0), EXPERT, PY.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CKPT=$(realpath "${CKPT:?set CKPT to the dir with m1/ m2/ m4/ values/}")
OUT=$(realpath -m "${1:-outputs/safety_eval/incl57.0_sp0.25}")
# nominal = the expert's training env (no perturbation). Every env ends its episodes only at the clip end (timeout) or
# 1 s after the first ground contact (SAFETY_TERM=false: the expert's own tracking terminations on nominal instead)
ENVS=${ENVS:-"safety_training rung_removal shaky_rungs ladder_friction_drop nominal"}
EPISODES=${EPISODES:-100}
METHODS=${METHODS:-"[m1,m2,m4,expert_sv_m4,expert_lambda_m4,expert_sv_m1,expert_sv_m2,expert]"}
SEED=${SEED:-0}
EXPERT=$(realpath "${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}")
PY=${PY:-python}
newest() { ls -t "$1"/*.pt | head -1; }
M1=${M1:-$(newest "$CKPT/m1")}
M2=${M2:-$(newest "$CKPT/m2")}
M4=${M4:-$(newest "$CKPT/m4")}
echo "m1 $M1"; echo "m2 $M2"; echo "m4 $M4"
mkdir -p "$OUT"
cd "$REPO"
for env in $ENVS; do
  echo "== $env"
  st=true; [ "$env" = nominal ] && [ "${SAFETY_TERM:-true}" = false ] && st=false
  $PY scripts/safety_methods/eval_methods.py eval_env="$env" out_dir="$OUT/$env" expert_dir="$EXPERT" \
      episodes="$EPISODES" "methods=$METHODS" seed="$SEED" safety_termination=$st \
      m1_checkpoint="$M1" m2_checkpoint="$M2" m4_checkpoint="$M4" values_dir="$CKPT/values"
done
$PY scripts/safety_methods/summarize_eval.py "$OUT"
