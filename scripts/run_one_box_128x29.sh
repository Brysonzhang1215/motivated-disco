#!/usr/bin/env bash
set -euo pipefail
project=/opt/onebox128
cd "$project"
export PYTHONPATH="$project:$project/vendor/disco_rl"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 TF_GPU_ALLOCATOR=cuda_malloc_async XLA_PYTHON_CLIENT_ALLOCATOR=platform
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
py=/opt/onebox128-env/bin/python
config=configs/disco103_one_box_128x29q128.json
out=results/disco103_one_box_128x29q128
old=results/disco103_one_box_random_meta64
durable=/workspace/disco103_one_box_128x29q128
mkdir -p "$out" "$durable"
exec 9>/tmp/onebox128.lock
flock 9
# The checkpoint validates the entire configuration used to start discovery.
if [[ -f "$out/discovery/launch_config.json" ]]; then
    config="$out/discovery/launch_config.json"
fi
(while sleep 150; do
    for file in "$out"/discovery/discovery.pkl "$out"/*/checkpoint.pkl; do
        if [[ -f "$file" ]]; then
            dest="$durable/${file#"$out/"}"
            mkdir -p "$(dirname "$dest")"
            cp "$file" "$dest"
        fi
    done
done) &
mirror_pid=$!
trap 'status=$?; kill "$mirror_pid" 2>/dev/null || true; echo "$status" > "$out/exit"' EXIT
"$py" -u -m disco_experiments.one_box_data --config "$config" > "$out/levels.log" 2>&1
if [[ ! -s "$out/discovery/discovery.json" ]]; then
    "$py" -u -m disco_experiments.disco_further --config "$config" --fixed-query-length --output "$out/discovery" >> "$out/discovery.log" 2>&1
fi
"$py" -u -m disco_experiments.intrinsic_scale --arm disco103_further --seed 0 --steps 8000000 \
    --config "$config" --output "$out" --discovery "$out/discovery" > "$out/seed0.log" 2>&1
"$py" -u -m disco_experiments.one_box_scaled_report --output "$out" --previous "$old" > "$out/verification.log" 2>&1
cp -r "$out/." "$durable/"
