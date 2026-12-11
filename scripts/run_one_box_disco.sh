#!/usr/bin/env bash
# Run on the Runpod worker after installing the existing CUDA requirements.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-1m/bin/python}"
config=configs/disco103_one_box_random.json
output=results/disco103_one_box_random_1m
mkdir -p "$output"
"$python_bin" -u -m disco_experiments.one_box_data --config "$config" > "$output/dataset_verification.log" 2>&1
"$python_bin" -m pytest -q tests/test_one_box.py tests/test_intrinsic_scale.py \
    > "$output/tests.log" 2>&1
pids=()
for seed in 0 1 2; do
    "$python_bin" -u -m disco_experiments.intrinsic_scale \
        --arm disco103 --seed "$seed" --steps 1000000 \
        --config "$config" --output "$output" > "$output/disco103_seed${seed}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [[ "$status" -eq 0 ]]; then
    "$python_bin" -u -m disco_experiments.one_box_report --config "$config" --output "$output" \
        > "$output/verification.log" 2>&1
fi
exit "$status"
