#!/usr/bin/env bash
# Train the LadderMan depth student (multi-expert DAgger + PPO) on Hyak, resumable across requeue.
#
#   sw run --race --name lm-student -- bash scripts/hyak/train_student.sh [extra hydra overrides]
#
# Teachers: the paper12 grid {57,61,65,69} deg x {0.22,0.25,0.28} m, read in inclination-major order from
#   outputs/teachers/${TEACHER_TAG}/incl<deg>_sp<m>/checkpoints/${TEACHER_CKPT:-checkpoint_final.pt}
# Output dir is fixed (outputs/students/${STUDENT_TAG}/), so a requeued job resumes from its newest
# checkpoint_<N>.pt and trains only MAX_ITERS - N more iterations (the BC schedule continues from N).
# W&B: online, one fixed run id per student (WANDB_RUN_ID + WANDB_RESUME=allow). Needs WANDB_API_KEY.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

INCLS=(57.0 61.0 65.0 69.0)
SPACINGS=(0.22 0.25 0.28)
MAX_ITERS="${MAX_ITERS:-13000}"
TEACHER_TAG="${TEACHER_TAG:-paper12}"
STUDENT_TAG="${STUDENT_TAG:-paper12}"
OUT="outputs/students/${STUDENT_TAG}"
CKPT_DIR="${OUT}/checkpoints"
mkdir -p "${CKPT_DIR}"

if [[ -f "${CKPT_DIR}/checkpoint_final.pt" ]]; then
    echo "[train_student] ${STUDENT_TAG}: checkpoint_final.pt already exists, nothing to do"
    exit 0
fi

TEACHERS=()
for incl in "${INCLS[@]}"; do for sp in "${SPACINGS[@]}"; do
    c="$(pwd)/outputs/teachers/${TEACHER_TAG}/incl${incl}_sp${sp}/checkpoints/${TEACHER_CKPT:-checkpoint_final.pt}"
    if [[ ! -f "${c}" && -n "${TEACHER_FALLBACK_LATEST:-}" ]]; then   # smoke tests only
        d="$(dirname "${c}")"
        c="${d}/$(ls "${d}" | sed -n 's/^checkpoint_\([0-9][0-9]*\)\.pt$/\1/p' | sort -n | tail -1 | sed 's/^/checkpoint_/;s/$/.pt/')"
    fi
    [[ -f "${c}" ]] || { echo "[train_student] missing teacher checkpoint: ${c}"; exit 1; }
    TEACHERS+=("${c}")
done; done
TEACHER_LIST="[$(IFS=,; echo "${TEACHERS[*]}")]"
echo "[train_student] teachers (inclination-major):"; printf '  %s\n' "${TEACHERS[@]}"

LAST=$(ls "${CKPT_DIR}" 2>/dev/null | sed -n 's/^checkpoint_\([0-9][0-9]*\)\.pt$/\1/p' | sort -n | tail -1 || true)
if [[ -n "${LAST}" ]]; then
    REMAIN=$((MAX_ITERS - LAST))
    echo "[train_student] resuming from checkpoint_${LAST}.pt, ${REMAIN} iterations left"
    RESUME_ARGS=("checkpoint_path=$(pwd)/${CKPT_DIR}/checkpoint_${LAST}.pt" "algo.max_iters=${REMAIN}")
else
    echo "[train_student] fresh start, ${MAX_ITERS} iterations"
    RESUME_ARGS=("algo.max_iters=${MAX_ITERS}")
fi

WANDB_MODE_ARG=online
if [[ "${WANDB_DISABLED_SMOKE:-}" == 1 ]]; then
    WANDB_MODE_ARG=disabled
else
    : "${WANDB_API_KEY:?WANDB_API_KEY not set; forward it with sw (export locally before sw run)}"
    export WANDB_RUN_ID="${WANDB_RUN_ID:-${STUDENT_TAG}-student-${WANDB_ID_SUFFIX:-0}}"
    export WANDB_RESUME=allow
fi

exec python scripts/train.py algo=student task=student \
    "task.randomization.ladder_inclination_me_randomization.inclination_deg_list=[$(IFS=,; echo "${INCLS[*]}")]" \
    "task.randomization.ladder_inclination_me_randomization.spacing_list=[$(IFS=,; echo "${SPACINGS[*]}")]" \
    "algo.teacher_checkpoint_path_list=${TEACHER_LIST}" \
    "hydra.run.dir=${OUT}" \
    "wandb.mode=${WANDB_MODE_ARG}" \
    "wandb.tags=[student,${STUDENT_TAG}]" \
    "${RESUME_ARGS[@]}" "$@"
