#!/usr/bin/env bash
# Continue seed 0 from its full 3M checkpoint to 8M total moves on Runpod.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-1m/bin/python}"
config=configs/disco103_one_box_random_8m.json
output=results/disco103_one_box_random_8m
mkdir -p "$output"
"$python_bin" -u scripts/continue_one_box_run.py --parent results/disco103_one_box_random_3m \
    --output "$output" --config "$config" > "$output/continuation_setup.log" 2>&1
"$python_bin" -u -m disco_experiments.intrinsic_scale \
    --arm disco103 --seed 0 --steps 8000000 --config "$config" --output "$output" \
    > "$output/disco103_seed0.log" 2>&1
"$python_bin" -u -m disco_experiments.one_box_report --config "$config" --output "$output" \
    > "$output/verification.log" 2>&1
