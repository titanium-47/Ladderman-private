#!/usr/bin/env bash
# SimDist-style online dynamics finetuning (scripts/safety_methods/finetune_dyn_online.sh) of one env on Hyak.
#   sw run --partition gpu-a40 --account weirdlab --name dft-rr --time 2:00:00 -- bash scripts/hyak/dyn_online.sh rung_removal
# Output: outputs/safety_eval/dyn_online_incl57.0_sp0.25 (persistent; OUT= for another root).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -z "${WANDB_API_KEY:-}" && -f /mmfs1/home/sidhraja/.netrc ]]; then export NETRC=/mmfs1/home/sidhraja/.netrc; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bash scripts/safety_methods/finetune_dyn_online.sh "${1:?env}" "${OUT:-outputs/safety_eval/dyn_online_incl57.0_sp0.25}"
