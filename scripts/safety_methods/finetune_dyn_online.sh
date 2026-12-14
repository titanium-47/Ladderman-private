#!/usr/bin/env bash
# SimDist-style online dynamics finetuning (finetune_dyn_online.py) on one env, with the 100-episode
# expert -> MPPI-on-M4 evals (eval_methods.py methods=[expert_sv_mppi_m4]) of the pretrained model (eval_ep0) and of
# every checkpoint, each started as soon as its checkpoint exists (they overlap the finetuning).
#
#   bash scripts/safety_methods/finetune_dyn_online.sh <env> [out_root]
#
# Layout (summarize_finetune_simdist.py):
#   <out_root>/<env>/eval_ep0/rollouts.npz            pretrained dyn_k25
#   <out_root>/<env>/simdist/ft_ep<k>.pt, episodes.npz, finetune.log, wandb_id.txt, done.json
#   <out_root>/<env>/simdist/eval_ep<k>/rollouts.npz
# Env vars: MODELS (dyn_k25/ + heads.pt), VALUES (value_sv.pt), EXPERT, EVAL_AT ("50 100 200"), EPISODES (200),
# EVAL_EPISODES (100), PY, EXTRA (hydra overrides of the finetune).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
ENV_NAME=${1:?env}
OUT=$(realpath -m "${2:-outputs/safety_eval/dyn_online_incl57.0_sp0.25}")
MODELS=$(realpath "${MODELS:-outputs/safety_methods/incl57.0_sp0.25/m4_simdist/v1}")
VALUES=$(realpath "${VALUES:-outputs/safety_methods/incl57.0_sp0.25/values/v1}")
EXPERT=$(realpath "${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}")
EVAL_AT=${EVAL_AT:-"50 100 200"}
EPISODES=${EPISODES:-200}
EVAL_EPISODES=${EVAL_EPISODES:-100}
PY=${PY:-python}
SAVE_AT="[$(echo $EVAL_AT | tr ' ' ',')]"
D="$OUT/$ENV_NAME/simdist"
mkdir -p "$D" "$OUT/$ENV_NAME"; cd "$REPO"

evaluate() {  # <dynamics.pt> <out_dir>
  [ -f "$2/rollouts.npz" ] && return 0
  $PY scripts/safety_methods/eval_methods.py eval_env="$ENV_NAME" out_dir="$2" expert_dir="$EXPERT" \
      episodes="$EVAL_EPISODES" "methods=[expert_sv_mppi_m4]" seed=0 safety_termination=true m1_checkpoint=null \
      m2_checkpoint=null m4_checkpoint=null values_dir="$VALUES" mppi_m4.dynamics="$1" \
      mppi_m4.heads="$MODELS/heads.pt" > "$2.log" 2>&1 || true
  grep -E "^\[eval\] $ENV_NAME " "$2.log" || { echo "eval $2 failed"; tail -5 "$2.log"; }
}

pids=()
evaluate "$MODELS/dyn_k25/dynamics.pt" "$OUT/$ENV_NAME/eval_ep0" & pids+=($!)
if [ ! -f "$D/done.json" ]; then
  $PY scripts/safety_methods/finetune_dyn_online.py eval_env="$ENV_NAME" out_dir="$D" expert_dir="$EXPERT" \
      values_dir="$VALUES" mppi_m4.dynamics="$MODELS/dyn_k25/dynamics.pt" mppi_m4.heads="$MODELS/heads.pt" \
      episodes="$EPISODES" "save_at=$SAVE_AT" ${EXTRA:-} > "$D/finetune.log" 2>&1 &
  ft=$!
else
  ft=""
fi
for k in $EVAL_AT; do
  while [ ! -f "$D/ft_ep$k.pt" ] && [ -n "$ft" ] && ps -o pid= -p "$ft" > /dev/null; do sleep 15; done
  if [ -f "$D/ft_ep$k.pt" ]; then evaluate "$D/ft_ep$k.pt" "$D/eval_ep$k" & pids+=($!);
  else echo "no checkpoint ft_ep$k"; grep -E "Traceback|Error" "$D/finetune.log" | tail -5; fi
done
[ -n "$ft" ] && wait "$ft"
tail -2 "$D/finetune.log"
for p in "${pids[@]}"; do wait "$p"; done
echo "env $ENV_NAME done"
