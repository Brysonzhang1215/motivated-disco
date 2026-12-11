#!/usr/bin/env bash
set -euo pipefail
cd /opt/catch64
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl"
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out=results/catch64_seed8501
durable=/workspace/catch64_seed8501
mkdir -p "$out" "$durable"
exec 9>/tmp/catch64.lock
flock -n 9
mirror() {
    for arm in full reward_only frozen published; do
        if [[ -f "$out/$arm/discovery.pkl" ]]; then
            mkdir -p "$durable/$arm"
            cp "$out/$arm/discovery.pkl" "$durable/$arm/discovery.pkl"
        fi
    done
}
(while sleep 120; do mirror; done) &
mirror_pid=$!
trap 's=$?; kill "$mirror_pid" 2>/dev/null || true; echo "$s" > "$out/exit"' EXIT
for arm in full reward_only frozen published; do
    if [[ ! -f "$out/$arm/evaluation.json" ]]; then
        /opt/catch64-env/bin/python -u -m disco_experiments.catch_discovery "$arm" --output "$out" > "$out/$arm.log" 2>&1
    fi
    cp -r "$out/$arm" "$durable/"
done
