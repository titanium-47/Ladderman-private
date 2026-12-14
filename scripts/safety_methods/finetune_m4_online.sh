#!/usr/bin/env bash
# Online finetuning of M4 after the expert's MC alarm (finetune_m4_online.py) on each eval env and learning_starts
# value, then 100-episode expert -> M4 (MC) evals of the original M4 (ep0) and of ft_ep{50,100,200}, then the summary.
#
#   CKPT=outputs/safety_methods/incl57.0_sp0.25 bash scripts/safety_methods/finetune_m4_online.sh [out_root]
#
# CKPT holds m4/<checkpoint>.pt (newest, unless M4 is set) and values/value_sv.pt. Layout:
#   <out_root>/<env>/ls<LS>/            ft_ep<k>.pt, episodes.npz, wandb_id.txt (finetune_m4_online.py)
#   <out_root>/<env>/ls<LS>/eval_ep<k>/ rollouts.npz (eval_methods.py methods=[expert_sv_m4])
#   <out_root>/<env>/eval_ep0/          the original M4, shared by both LS values
# then scripts/safety_methods/summarize_finetune.py --wandb <out_root>: plots/, finetune_stats.npz, results.md, and the
# eval numbers posted to each finetune's wandb run.
# Env vars: ENVS, LS ("1000 250"), EVAL_AT ("50 100 200"), EPISODES (rollouts, 200), EVAL_EPISODES (100),
# PARALLEL (finetune runs at once, 5), GPU (0: Isaac does not fit on the 3080), EXPERT, PY, EXTRA (hydra overrides).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CKPT=$(realpath "${CKPT:?set CKPT to the dir with m4/ values/}")
OUT=$(realpath -m "${1:-outputs/safety_eval/m4_online_incl57.0_sp0.25}")
ENVS=${ENVS:-"rung_removal shaky_rungs ladder_friction_drop"}
LS=${LS:-"1000 250"}
EVAL_AT=${EVAL_AT:-"50 100 200"}
EPISODES=${EPISODES:-200}
EVAL_EPISODES=${EVAL_EPISODES:-100}
PARALLEL=${PARALLEL:-5}   # ~3.6 GB per Isaac process: 5 finetunes + 1 eval fit in the 3090 Ti's 24 GB
GPU=${GPU:-0}
EXPERT=$(realpath "${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}")
PY=${PY:-python}
M4=$(realpath "${M4:-$(ls -t "$CKPT"/m4/*.pt | head -1)}")
SAVE_AT="[$(echo $EVAL_AT | tr ' ' ',')]"
echo "m4 $M4"; mkdir -p "$OUT"; cd "$REPO"
export CUDA_VISIBLE_DEVICES=$GPU

evaluate() {  # <env> <checkpoint> <out_dir>
  [ -f "$3/rollouts.npz" ] && return 0
  $PY scripts/safety_methods/eval_methods.py eval_env="$1" out_dir="$3" expert_dir="$EXPERT" episodes="$EVAL_EPISODES" \
      "methods=[expert_sv_m4]" seed=0 safety_termination=true m1_checkpoint=null m2_checkpoint=null \
      m4_checkpoint="$2" values_dir="$CKPT/values" > "$3.log" 2>&1 || true
  grep -E "^\[eval\] $1 " "$3.log" || { echo "eval $3 failed"; tail -5 "$3.log"; return 1; }
}

finetune_and_eval() {  # <env> <ls>
  local d="$OUT/$1/ls$2"
  mkdir -p "$d"
  if [ ! -f "$d/done.json" ]; then
    $PY scripts/safety_methods/finetune_m4_online.py eval_env="$1" out_dir="$d" expert_dir="$EXPERT" \
        m4_checkpoint="$M4" values_dir="$CKPT/values" episodes="$EPISODES" "save_at=$SAVE_AT" \
        finetune.learning_starts="$2" ${EXTRA:-} > "$d/finetune.log" 2>&1 \
      || { echo "finetune $d failed"; grep -E "Traceback|Error" "$d/finetune.log" | tail -5; return 1; }
  fi
  tail -1 "$d/finetune.log"
  for k in $EVAL_AT; do evaluate "$1" "$d/ft_ep$k.pt" "$d/eval_ep$k"; done
}

pids=()
fail=0
for env in $ENVS; do
  for ls in $LS; do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n || true; done
    finetune_and_eval "$env" "$ls" & pids+=($!)
  done
done
for env in $ENVS; do mkdir -p "$OUT/$env"; evaluate "$env" "$M4" "$OUT/$env/eval_ep0" || fail=1; done   # baselines
for p in "${pids[@]}"; do wait "$p" || fail=1; done
$PY scripts/safety_methods/summarize_finetune.py --wandb "$OUT"
exit $fail
