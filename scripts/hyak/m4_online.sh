#!/usr/bin/env bash
# Online M4 finetuning (scripts/safety_methods/finetune_m4_online.sh) on Hyak (sw run --race).
#
#   sw run --race --name m4o-fd250 --time 8:00:00 -- bash scripts/hyak/m4_online.sh finetune ladder_friction_drop 250
#   sw run --race --name m4o-base --time 2:00:00 -- bash scripts/hyak/m4_online.sh baselines rung_removal shaky_rungs
#
# finetune <env> <ls>: one finetune run + its evals (+ the env's original-M4 baseline eval, skipped if present).
# baselines <env...>: only the original-M4 (eval_ep0) evals.
# Inputs: $CKPT (m4/<ckpt>.pt, values/), default the copies in outputs/safety_methods/incl57.0_sp0.25/online_inputs.
# Output: outputs/safety_eval/m4_online_incl57.0_sp0.25 (persistent), same layout as the local runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
STAGE="${1:?stage: finetune | baselines}"; shift
export CKPT="${CKPT:-outputs/safety_methods/incl57.0_sp0.25/online_inputs}"
export EXPERT="${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}"
OUT="${OUT:-outputs/safety_eval/m4_online_incl57.0_sp0.25}"
if [[ -z "${WANDB_API_KEY:-}" && -f /mmfs1/home/sidhraja/.netrc ]]; then export NETRC=/mmfs1/home/sidhraja/.netrc; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
case "${STAGE}" in
    finetune)
        ENVS="$1" LS="$2" PY=python bash scripts/safety_methods/finetune_m4_online.sh "${OUT}"
        ;;
    baselines)
        M4=$(ls -t "${CKPT}"/m4/*.pt | head -1)
        for env in "$@"; do
            d="${OUT}/${env}/eval_ep0"
            [[ -f "${d}/rollouts.npz" ]] && continue
            mkdir -p "${d}"
            python scripts/safety_methods/eval_methods.py eval_env="${env}" out_dir="${d}" expert_dir="${EXPERT}" \
                episodes=100 "methods=[expert_sv_m4]" seed=0 safety_termination=true m1_checkpoint=null \
                m2_checkpoint=null m4_checkpoint="${M4}" values_dir="${CKPT}/values"
        done
        ;;
    *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
