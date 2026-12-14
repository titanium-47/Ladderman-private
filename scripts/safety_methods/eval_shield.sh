#!/usr/bin/env bash
# Model-based shields on the expert (simdist.md) on the expert training env, safety_training and the eval envs, then
# the statistics and bar plots (scripts/safety_methods/summarize_eval.py; all metrics on every env).
#
#   CKPT=outputs/safety_methods/incl57.0_sp0.25 bash scripts/safety_methods/eval_shield.sh [out_root]
#
# CKPT holds dynamics/v2/dynamics.pt (train_dynamics.py), model_heads/v1/heads.pt (train_model_heads.py) and
# values/value_{sv,lambda}.pt (recorded for every env, as in eval_methods.sh). Per env: <out_root>/<env>/rollouts.npz.
# View with scripts/safety_methods/viser_eval.py --root <out_root>.
# Env vars: ENVS, EPISODES (100 per method), METHODS (hydra list), SEED (0), EXPERT, PY, DYN, HEADS, MPPI (hydra
# overrides of shield.mppi, e.g. "shield.mppi.num_samples=200").
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CKPT=$(realpath "${CKPT:?set CKPT to the dir with dynamics/ model_heads/ values/}")
OUT=$(realpath -m "${1:-outputs/safety_eval/shield_incl57.0_sp0.25}")
ENVS=${ENVS:-"nominal safety_training rung_removal shaky_rungs ladder_friction_drop"}
EPISODES=${EPISODES:-100}
METHODS=${METHODS:-"[expert,shield_mc,shield_mc_dev,shield_dmg,shield_dmg_dev]"}
SEED=${SEED:-0}
EXPERT=$(realpath "${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}")
DYN=$(realpath "${DYN:-$CKPT/dynamics/v2/dynamics.pt}")
HEADS=$(realpath "${HEADS:-$CKPT/model_heads/v1/heads.pt}")
PY=${PY:-python}
mkdir -p "$OUT"
cd "$REPO"
for env in $ENVS; do
  echo "== $env"
  $PY scripts/safety_methods/eval_methods.py eval_env="$env" out_dir="$OUT/$env" expert_dir="$EXPERT" \
      episodes="$EPISODES" "methods=$METHODS" seed="$SEED" values_dir="$CKPT/values" \
      shield.dynamics="$DYN" shield.heads="$HEADS" ${MPPI:-}
done
# shellcheck disable=SC2086
$PY scripts/safety_methods/summarize_eval.py "$OUT" --envs $ENVS --track-envs $ENVS
