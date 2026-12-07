#!/usr/bin/env bash
# Train ONE LadderMan teacher on Hyak, resumable across SLURM preemption/requeue.
#
#   sw run --race --name teacher-57.0-0.22 -- bash scripts/hyak/train_teacher.sh 57.0 0.22 [extra hydra overrides]
#
# - Output dir is fixed per teacher: outputs/teachers/<TAG>/incl<deg>_sp<m>/ (persistent via sw.yaml),
#   so a requeued job finds its own checkpoints.
# - If checkpoints/checkpoint_final.pt exists, the teacher is done and the job exits 0.
# - Otherwise it resumes from the newest checkpoint_<N>.pt and trains only the remaining
#   MAX_ITERS - N iterations (train.py runs `max_iters` more iterations after the restored counter).
# - W&B: online, and the run id is fixed per teacher (WANDB_RUN_ID + WANDB_RESUME=allow), so a
#   resumed job continues the same W&B run. Needs WANDB_API_KEY forwarded by sw.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

INCL="${1:?inclination_deg}"; SP="${2:?rung_spacing}"; shift 2
MAX_ITERS="${MAX_ITERS:-7500}"
TAG="${TEACHER_TAG:-paper12}"
NAME="incl${INCL}_sp${SP}"
OUT="outputs/teachers/${TAG}/${NAME}"
CKPT_DIR="${OUT}/checkpoints"
mkdir -p "${CKPT_DIR}"

if [[ -f "${CKPT_DIR}/checkpoint_final.pt" ]]; then
    echo "[train_teacher] ${NAME}: checkpoint_final.pt already exists, nothing to do"
    exit 0
fi

RESUME_ARGS=()
LAST=$(ls "${CKPT_DIR}" 2>/dev/null | sed -n 's/^checkpoint_\([0-9][0-9]*\)\.pt$/\1/p' | sort -n | tail -1 || true)
if [[ -n "${LAST}" ]]; then
    REMAIN=$((MAX_ITERS - LAST))
    echo "[train_teacher] ${NAME}: resuming from checkpoint_${LAST}.pt, ${REMAIN} iterations left"
    RESUME_ARGS=("checkpoint_path=$(pwd)/${CKPT_DIR}/checkpoint_${LAST}.pt" "algo.max_iters=${REMAIN}")
else
    echo "[train_teacher] ${NAME}: fresh start, ${MAX_ITERS} iterations"
    RESUME_ARGS=("algo.max_iters=${MAX_ITERS}")
fi

: "${WANDB_API_KEY:?WANDB_API_KEY not set; forward it with sw (export locally before sw run)}"
export WANDB_RUN_ID="${WANDB_RUN_ID:-${TAG}-teacher-${INCL}-${SP}-${WANDB_ID_SUFFIX:-0}}"
WANDB_RUN_ID="${WANDB_RUN_ID//./p}"
export WANDB_RESUME=allow

exec python scripts/train.py algo=teacher task=teacher \
    task.command.ladder_config.inclination_deg="${INCL}" \
    task.command.ladder_config.rung_spacing="${SP}" \
    "hydra.run.dir=${OUT}" \
    wandb.mode=online \
    "wandb.tags=[teacher,${TAG}]" \
    "${RESUME_ARGS[@]}" "$@"
