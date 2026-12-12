#!/usr/bin/env bash
# DOHJ-PPO (Avoid) safety policy + safety value on Hyak (sw run --race). Resumes after a preemption / requeue.
#
#   sw run --race --name dohj --time 16:00:00 -- bash scripts/hyak/dohj.sh
#       train (cfg/dohj_safety.yaml), then evaluate policy_final.pt and the expert baseline from the same
#       reset states (eval_policy_final.json / eval_expert.json in the output dir)
#   sw run --race --name dohj-eval --time 2:00:00 -- bash scripts/hyak/dohj.sh eval
#       evaluation only
# Data: outputs/safefall_v4_500/{push,slip,push_slip}/failures.npz (persistent; recorded with record_failures.py).
# W&B: WANDB_MODE=offline by default (no key on the submit host); sync later with `wandb sync <out_dir>/wandb/...`.
# Output (persistent): outputs/dohj_safety/<expert>/<RUN_NAME>/
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

EXPERT="${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}"
NAME="$(basename "${EXPERT}")"
RUN_NAME="${RUN_NAME:-dohj}"
OUT="outputs/dohj_safety/${NAME}/${RUN_NAME}"
STAGE="${1:-all}"; [[ $# -gt 0 ]] && shift
mkdir -p "${OUT}"
for m in push slip push_slip; do
    [[ -f "outputs/safefall_v4_500/${m}/failures.npz" ]] || { echo "missing outputs/safefall_v4_500/${m}/failures.npz"; exit 1; }
done
COMMON=(expert_dir="${EXPERT}" out_dir="${OUT}" run_name="${RUN_NAME}")

if [[ ( "${STAGE}" == all && ! -f "${OUT}/policy_final.pt" ) || "${STAGE}" == train ]]; then
    python scripts/dohj/train_dohj.py "${COMMON[@]}" "hydra.run.dir=${OUT}/hydra" \
        wandb_mode="${WANDB_MODE:-offline}" max_hours="${MAX_HOURS:-13.0}" "$@"
fi
if [[ "${STAGE}" == all || "${STAGE}" == eval ]]; then
    [[ -f "${OUT}/eval_policy_final.json" ]] || python scripts/dohj/train_dohj.py "${COMMON[@]}" mode=eval \
        eval_checkpoint="${OUT}/policy_final.pt" "hydra.run.dir=${OUT}/hydra_eval" "$@"
    [[ -f "${OUT}/eval_expert.json" ]] || python scripts/dohj/train_dohj.py "${COMMON[@]}" mode=eval policy=expert \
        "hydra.run.dir=${OUT}/hydra_eval_expert" "$@"
fi
