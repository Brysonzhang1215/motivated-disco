#!/usr/bin/env bash
set -euo pipefail
project=/opt/onebox-meta64
cd "$project"
export PYTHONPATH="$project:$project/vendor/disco_rl"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
py=/opt/onebox64-env/bin/python
config=configs/disco103_one_box_random_meta64.json
out=results/disco103_one_box_random_meta64
durable=/workspace/disco103_one_box_random_meta64
mkdir -p "$out" "$durable"
exec 9>/tmp/onebox64.lock
flock -n 9
(while sleep 100; do
    for file in discovery/discovery.pkl disco103_further_seed0/checkpoint.pkl; do
        if [[ -f "$out/$file" ]]; then
            mkdir -p "$durable/$(dirname "$file")"
            cp "$out/$file" "$durable/$file"
        fi
    done
done) &
mirror_pid=$!
trap 'status=$?; kill "$mirror_pid" 2>/dev/null || true; echo "$status" > "$out/exit"' EXIT
"$py" -u -m disco_experiments.one_box_data --config "$config" > "$out/levels.log" 2>&1
"$py" -u -m disco_experiments.disco_further --config "$config" --fixed-query-length --output "$out/discovery" > "$out/discovery.log" 2>&1
"$py" -u -m disco_experiments.intrinsic_scale --arm disco103_further --seed 0 --steps 8000000 --config "$config" --output "$out" --discovery "$out/discovery" > "$out/training.log" 2>&1
"$py" -u -m disco_experiments.one_box_meta_report --output "$out" > "$out/verification.log" 2>&1
cp -r "$out/." "$durable/"
