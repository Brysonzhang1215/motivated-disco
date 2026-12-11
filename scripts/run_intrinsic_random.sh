#!/usr/bin/env bash
# Run one method at a time on Runpod; review intrinsic results before further discovery.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-1m/bin/python}"
arm="${1:-hybrid10}"
config=configs/intrinsic_two_box_random25.json
output=results/intrinsic_two_box_random25_10m
intrinsic=results/intrinsic_two_box_random25
mkdir -p "$output"
if [[ "$arm" == hybrid10 ]]; then
    discovery="$intrinsic"
    "$python_bin" -u -m disco_experiments.intrinsic_experiment \
        --phase discover --config "$config" --output "$discovery"
elif [[ "$arm" == disco103_further ]]; then
    discovery="$output/discovery"
    "$python_bin" -u -m disco_experiments.disco_further \
        --config "$config" --reference "$intrinsic/discovery.json" --output "$discovery"
else
    echo "Expected hybrid10 or disco103_further" >&2
    exit 2
fi
pids=()
for seed in 0 1 2; do
    "$python_bin" -u -m disco_experiments.intrinsic_scale \
        --arm "$arm" --seed "$seed" --steps 10000000 \
        --config "$config" --output "$output" --discovery "$discovery" \
        > "$output/${arm}_seed${seed}.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [[ $status -eq 0 ]]; then
    "$python_bin" -u -m disco_experiments.intrinsic_random_report \
        --arm "$arm" --output "$output" --intrinsic "$intrinsic"
fi
exit "$status"
