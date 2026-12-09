#!/usr/bin/env bash
# SafeFall on the ladder, on Hyak (sw run --race). Every stage resumes after a preemption / requeue.
#
#   sw run --race --name safefall-data --time 4:00:00 --mem-per-gpu 64 -- bash scripts/hyak/safefall.sh data
#       perturbed-expert rollouts (record_failures.py, lite, NUM_BATCHES x NUM_ENVS) + the GRU fall predictor
#   sw run --race --name safefall-ppo --time 16:00:00 -- bash scripts/hyak/safefall.sh safety ppo
#   sw run --race --name safefall-sac --time 16:00:00 -- bash scripts/hyak/safefall.sh safety flashsac
#   sw run --race --name safefall-base --time 2:00:00 -- bash scripts/hyak/safefall.sh safety expert total_env_steps=3e7
#       baseline: the expert keeps control after the detection (damage without SafeFall)
# W&B: online by default (project ladderman, run id safefall-<expert>-<algo>, resumed on requeue); needs WANDB_API_KEY
# exported in the submitting shell. WANDB_MODE=offline to log locally (sync later with `wandb sync`).
#
# Outputs (persistent): outputs/safefall_big/<expert>/{failures_b*.npz, predictor.pt, predictor.json}
#                       outputs/safefall_safety/<expert>/<algo>/{latest.pt, policy_*.pt, metrics.jsonl}
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

EXPERT="${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}"
NAME="$(basename "${EXPERT}")"
DATA="outputs/safefall_big/${NAME}"
STAGE="${1:?stage: data | safety <algo>}"; shift

case "${STAGE}" in
data)
    python scripts/record_failures.py expert_dir="${EXPERT}" keep_all=true lite=true \
        num_batches="${NUM_BATCHES:-8}" task.num_envs="${NUM_ENVS:-4096}" out_dir="${DATA}" \
        "hydra.run.dir=outputs/safefall_big/${NAME}/hydra" "$@"
    python scripts/safefall/train_predictor.py --data "${DATA}" --out "${DATA}/predictor.pt"
    ;;
safety)
    ALGO="${1:?algo: ppo | flashsac | expert | default_pose}"; shift
    [[ -f "${DATA}/predictor.pt" ]] || { echo "missing ${DATA}/predictor.pt, run the data stage first"; exit 1; }
    OUT="outputs/safefall_safety/${NAME}/${ALGO}"
    mkdir -p "${OUT}"
    WANDB_MODE="${WANDB_MODE:-online}"
    if [[ "${WANDB_MODE}" == online ]]; then
        : "${WANDB_API_KEY:?WANDB_API_KEY not set; export it locally before sw run (sw forwards WANDB_*), or WANDB_MODE=offline}"
    fi
    python scripts/safefall/train_safety.py algo_name="${ALGO}" expert_dir="${EXPERT}" \
        predictor_path="${DATA}/predictor.pt" out_dir="${OUT}" "hydra.run.dir=${OUT}/hydra" \
        wandb_mode="${WANDB_MODE}" max_hours="${MAX_HOURS:-15.5}" "$@"
    ;;
*)
    echo "unknown stage ${STAGE}"; exit 1 ;;
esac
