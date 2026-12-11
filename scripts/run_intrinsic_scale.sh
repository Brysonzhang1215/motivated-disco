#!/usr/bin/env bash
# Run on the GPU pod from the project root.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-1m/bin/python}"
output="${1:-results/intrinsic_two_box_minimal_1m}"
ten_discovery="${2:-results/intrinsic_two_box_minimal}"
config="${3:-configs/intrinsic_two_box_minimal.json}"
mkdir -p "$output"
"$python_bin" -u -m disco_experiments.intrinsic_experiment --phase discover --config "$config" --output "$ten_discovery"
run_arm() {
    local arm=$1
    local options=()
    if [[ "$arm" == hybrid10 ]]; then
        options+=(--discovery "$ten_discovery")
    elif [[ "$arm" == disco103_further ]]; then
        "$python_bin" -u -m disco_experiments.disco_further \
            --config "$config" --reference "$ten_discovery/discovery.json" --output "$output/discovery" || return 1
        options+=(--discovery "$output/discovery")
    fi
    for seed in 0 1 2; do
        "$python_bin" -u -m disco_experiments.intrinsic_scale --arm "$arm" --seed "$seed" \
            --config "$config" --output "$output" "${options[@]}" || return 1
    done
}
pids=()
for arm in disco103 disco103_further hybrid10; do
    run_arm "$arm" > "$output/$arm.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [[ $status -eq 0 ]]; then
    "$python_bin" -u -m disco_experiments.intrinsic_scale_report --output "$output" --inner10 "$ten_discovery"
fi
exit "$status"
