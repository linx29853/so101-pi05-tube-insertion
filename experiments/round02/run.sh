#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints}"
export OPENPI_ROOT="${OPENPI_ROOT:-$HOME/openpi}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
export PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$OPENPI_ROOT/scripts"
export HF_HOME="${TMPDIR:-/tmp}/so101-round02-hf-$UID" HF_LEROBOT_HOME="$PWD/datasets" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ ${1:-check} != train && ${1:-check} != resume ]]; then export JAX_PLATFORMS=cpu; fi
exec "${PYTHON:-$OPENPI_ROOT/.venv/bin/python}" -u pipeline.py "$@"
