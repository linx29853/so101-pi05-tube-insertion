#!/bin/bash
set -eu
cd "$(dirname "$0")"
ROOT=$(cd ../.. && pwd)
export READY="${READY:-$ROOT/pi05_ready}"
OPENPI="${OPENPI:-$ROOT/third_party/openpi}"
export CKPT="${CKPT:-$ROOT/checkpoints/round01/5000}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$ROOT/openpi_cache}"
export HF_HOME=${HF_CACHE_EXT:-$HOME/.cache/so101_ext} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_LEROBOT_HOME="$READY/datasets" PYTHONPATH="$READY:$OPENPI/scripts:$OPENPI/src"
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec "$OPENPI/.venv/bin/python" -u "$@"
