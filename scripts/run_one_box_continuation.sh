#!/usr/bin/env bash
# Continue only seeds 0 and 1 from 1M to 3M moves on a Runpod GPU.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-1m/bin/python}"
config=configs/disco103_one_box_random_3m.json
output=results/disco103_one_box_random_3m
mkdir -p "$output"
"$python_bin" -u scripts/continue_one_box_run.py --parent results/disco103_one_box_random_1m \
    --output "$output" --config "$config" > "$output/continuation_setup.log" 2>&1
pids=()
for seed in 0 1; do
    "$python_bin" -u -m disco_experiments.intrinsic_scale \
        --arm disco103 --seed "$seed" --steps 3000000 --config "$config" --output "$output" \
        > "$output/disco103_seed${seed}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" -eq 0 ]]; then
    "$python_bin" -u -m disco_experiments.one_box_report --config "$config" --output "$output" \
        > "$output/verification.log" 2>&1
fi
exit "$status"
