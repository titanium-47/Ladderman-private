#!/usr/bin/env bash
# One-time (re-runnable) setup of the LadderMan conda env on Hyak.
#
# Run it THROUGH slurm_wrangler, so it executes inside the job container with the synced code
# at /workspace/ladderman (the same path every training job uses):
#
#     sw run --race --time 6:00:00 -- bash scripts/hyak/setup_env.sh
#
# It installs Miniforge into $LADDERMAN_ENV/miniforge3 (persistent /mmfs1, set in sw.yaml) and
# then runs the repo's own setup.sh. That creates the `ladderman` env (Python 3.10, Isaac Sim
# 4.5.0), clones Isaac Lab v2.2.0 into $LADDERMAN_ENV/IsaacLab, and installs this repo
# editable from /workspace/ladderman. Miniforge is used instead of Miniconda because the
# defaults channels need an interactive Terms-of-Service acceptance.
set -euo pipefail

: "${LADDERMAN_ENV:?LADDERMAN_ENV is not set (expected from sw.yaml env)}"
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_BASE="${LADDERMAN_ENV}/miniforge3"
mkdir -p "${LADDERMAN_ENV}"

# Inside sw jobs /tmp is bound to GPFS (<project>/tmp), so pip would write every Isaac Sim
# wheel and its unpacked tree to GPFS before installing it. Keep that scratch node-local:
# /sw_home lives on the node's local disk.
export TMPDIR=/sw_home/tmp
mkdir -p "${TMPDIR}"

if [[ ! -x "${CONDA_BASE}/bin/conda" ]]; then
    echo "[setup_env] installing Miniforge into ${CONDA_BASE}"
    curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
        -o "${TMPDIR}/miniforge.sh"
    bash "${TMPDIR}/miniforge.sh" -b -p "${CONDA_BASE}"
    rm -f "${TMPDIR}/miniforge.sh"
fi

# setup.sh uses the conda it finds on PATH. sw.yaml presets CONDA_PREFIX/PATH for the finished env.
unset CONDA_PREFIX CONDA_DEFAULT_ENV
export PATH="${CONDA_BASE}/bin:${PATH}"
export PIP_NO_CACHE_DIR=1          # no wheel cache: a one-off install, saves ~15 GB of local disk
export ISAACLAB_DIR="${LADDERMAN_ENV}/IsaacLab"
export ENV_NAME=ladderman

bash "${REPO_DIR}/setup.sh"

# Smoke test: Isaac Sim boots headless on the GPU and LadderMan imports from the synced code.
"${CONDA_BASE}/envs/${ENV_NAME}/bin/python" - <<'PY'
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import isaaclab, active_adaptation
print("[setup_env] isaaclab from", isaaclab.__file__)
print("[setup_env] active_adaptation from", active_adaptation.__file__)
assert active_adaptation.__file__.startswith("/workspace/ladderman/"), "ladderman must import from the synced code"
print("[setup_env] LadderMan env ready", flush=True)
app.close()
PY
