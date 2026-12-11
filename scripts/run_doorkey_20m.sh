#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD:$PWD/vendor/disco_rl"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_command_buffer=}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYGAME_HIDE_SUPPORT_PROMPT=1

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT="${DOORKEY_OUTPUT:-results/disco103_doorkey_5x5_20m}"
mkdir -p "$OUTPUT"
"$PYTHON_BIN" -m disco_experiments.doorkey_verify --output "$OUTPUT" --environment-only
args=(--config configs/disco103_doorkey_5x5_20m.json --output "$OUTPUT")
if [[ -n "${DOORKEY_DURABLE:-}" ]]; then args+=(--durable "$DOORKEY_DURABLE"); fi
"$PYTHON_BIN" -m disco_experiments.doorkey_train "${args[@]}"
"$PYTHON_BIN" -m disco_experiments.doorkey_verify --output "$OUTPUT"
