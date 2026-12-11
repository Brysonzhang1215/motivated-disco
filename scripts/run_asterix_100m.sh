#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl"
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_command_buffer=}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT="${ASTERIX_OUTPUT:-results/disco103_asterix_100m}"
RESUME="${ASTERIX_RESUME:-results/disco103_asterix_40m}"
CONFIG=configs/disco103_asterix_100m.json
mkdir -p "$OUTPUT"
"$PYTHON_BIN" -m disco_experiments.asterix_verify --output "$OUTPUT" --config "$CONFIG" --preflight --resume-from "$RESUME"
args=(--config "$CONFIG" --output "$OUTPUT" --resume-from "$RESUME")
if [[ -n "${ASTERIX_DURABLE:-}" ]]; then args+=(--durable "$ASTERIX_DURABLE"); fi
"$PYTHON_BIN" -m disco_experiments.asterix_train "${args[@]}"
"$PYTHON_BIN" -m disco_experiments.asterix_verify --output "$OUTPUT"
