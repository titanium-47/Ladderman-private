#!/usr/bin/env bash
# Safety methods M1-M4 on Hyak (sw run --race). Every stage resumes after a preemption / requeue.
#
#   sw run --race --name sm-m1 --time 16:00:00 -- bash scripts/hyak/safety_methods.sh m1
#   sw run --race --name sm-m2 --time 16:00:00 -- bash scripts/hyak/safety_methods.sh m2
#   sw run --race --name sm-dataset --time 4:00:00 --mem-per-gpu 96 -- bash scripts/hyak/safety_methods.sh dataset
#   sw run --race --name sm-values --time 8:00:00 --mem-per-gpu 96 -- bash scripts/hyak/safety_methods.sh values
#   sw run --race --name sm-m3 --time 16:00:00 --mem-per-gpu 96 -- bash scripts/hyak/safety_methods.sh m3
#   sw run --race --name sm-m4 --time 16:00:00 --mem-per-gpu 96 -- bash scripts/hyak/safety_methods.sh m4
#   (mixcheck: the M1/M2 advantage-mixing diagnostic; smoke: every stage, tiny)
# Extra Hydra overrides after the stage name are passed to the python script.
#
# Storage: datasets / checkpoints under $SM_ROOT (scrubbed); final checkpoints are also copied to the persistent
# outputs/safety_methods/. W&B: project ladderman, group safety_methods, online. Compute jobs run with HOME=/sw_home,
# so without WANDB_API_KEY the key comes from the klone ~/.netrc (NETRC, /mmfs1 is bound into the container).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

STAGE="${1:?stage: m1 | m2 | mixcheck | dataset | values | dynamics | m3 | m4 | smoke}"; shift
SM_ROOT="${SM_ROOT:-/mmfs1/gscratch/scrubbed/sidhraja/ladderman/safety_methods}"
EXPERT="${EXPERT:-outputs/teachers/paper12/incl57.0_sp0.25}"
NAME="$(basename "${EXPERT}")"
RUN="${RUN:-v1}"
PERSIST="outputs/safety_methods/${NAME}"
mkdir -p "${SM_ROOT}" "${PERSIST}"
[[ -f "${EXPERT}/checkpoints/checkpoint_final.pt" ]] || { echo "missing expert ${EXPERT}"; exit 1; }

export WANDB_MODE="${WANDB_MODE:-online}"
if [[ -z "${WANDB_API_KEY:-}" && -f /mmfs1/home/sidhraja/.netrc ]]; then
    export NETRC=/mmfs1/home/sidhraja/.netrc
fi
export WANDB_DIR="${SM_ROOT}/wandb_cache"; mkdir -p "${WANDB_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

DATASET="${SM_ROOT}/dataset/${NAME}"
COMMON=(expert_dir="${EXPERT}" wandb.mode="${WANDB_MODE}")

copy_final() {  # $1 = run dir: keep the final checkpoint(s) on persistent storage too
    local dst="${PERSIST}/$(basename "$(dirname "$1")")/$(basename "$1")"
    mkdir -p "${dst}"
    cp -f "$1"/*final*.pt "$1"/cfg.yaml "${dst}/" 2>/dev/null || true
    cp -f "$1"/checkpoints/checkpoint_final.pt "${dst}/" 2>/dev/null || true
}

case "${STAGE}" in
    m1|m2)
        D="${SM_ROOT}/${STAGE}_$([[ ${STAGE} == m1 ]] && echo damage_ppo || echo dohj_mix)/${RUN}"
        python scripts/safety_methods/train_ppo.py method="${STAGE}" out_dir="${D}" run_name="${RUN}" \
            max_hours="${MAX_HOURS:-15.3}" "${COMMON[@]}" "$@"
        copy_final "${D}"
        ;;
    mixcheck)
        python scripts/safety_methods/train_ppo.py mode=check_mixing out_dir="${SM_ROOT}/mixcheck/${RUN}" "${COMMON[@]}" "$@"
        ;;
    dataset)
        python scripts/safety_methods/collect_dataset.py out_dir="${DATASET}" "${COMMON[@]}" "$@"
        ;;
    values)
        python scripts/safety_methods/train_values.py dataset_dir="${DATASET}" out_dir="${SM_ROOT}/values/${RUN}" \
            wandb.mode="${WANDB_MODE}" "$@"
        python scripts/safety_methods/train_dynamics.py dataset_dir="${DATASET}" out_dir="${SM_ROOT}/dynamics/${RUN}" \
            wandb.mode="${WANDB_MODE}" "$@"
        for d in values dynamics; do mkdir -p "${PERSIST}/${d}/${RUN}"; cp -f "${SM_ROOT}/${d}/${RUN}"/*.pt "${SM_ROOT}/${d}/${RUN}"/*.json "${PERSIST}/${d}/${RUN}/" 2>/dev/null || true; done
        ;;
    dynamics)
        python scripts/safety_methods/train_dynamics.py dataset_dir="${DATASET}" out_dir="${SM_ROOT}/dynamics/${RUN}" \
            wandb.mode="${WANDB_MODE}" "$@"
        mkdir -p "${PERSIST}/dynamics/${RUN}"; cp -f "${SM_ROOT}/dynamics/${RUN}"/*.pt "${SM_ROOT}/dynamics/${RUN}"/*.json "${PERSIST}/dynamics/${RUN}/" 2>/dev/null || true
        ;;
    m3|m4)
        D="${SM_ROOT}/${STAGE}_$([[ ${STAGE} == m3 ]] && echo sac_damage || echo sac_hj)/${RUN}"
        python scripts/safety_methods/train_sac.py method="${STAGE}" dataset_dir="${DATASET}" out_dir="${D}" \
            run_name="${RUN}" max_hours="${MAX_HOURS:-15.3}" "${COMMON[@]}" "$@"
        copy_final "${D}"
        ;;
    smoke)
        S="${SM_ROOT}/smoke"; rm -rf "${S}"
        python scripts/safety_methods/train_ppo.py method=m1 out_dir="${S}/m1" task.num_envs=256 max_iters=3 \
            save_interval=2 print_interval=1 algo_common.critic_warmup_iters=1 "${COMMON[@]}" wandb.group=safety_methods_smoke
        python scripts/safety_methods/train_ppo.py method=m2 out_dir="${S}/m2" task.num_envs=256 max_iters=3 \
            save_interval=2 print_interval=1 algo_common.critic_warmup_iters=1 "${COMMON[@]}" wandb.group=safety_methods_smoke
        echo "SMOKE OK"
        ;;
    *) echo "unknown stage ${STAGE}"; exit 1;;
esac
