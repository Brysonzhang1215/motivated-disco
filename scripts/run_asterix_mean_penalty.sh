#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
out=${ASTERIX_OUTPUT:?Set the pilot output directory}
durable=${ASTERIX_DURABLE:?Set a separate pilot backup directory}
baseline=${ASTERIX_BASELINE:?Set the verified 10M original Asterix run directory}
python_bin=${PYTHON_BIN:-/opt/asterix-venv/bin/python}
mkdir -p "$out" "$durable"
exec 9>"$out/pilot.lock"
flock -n 9
trap 'echo "$?" > "$out/exit_code"' EXIT
cd "$root"
export PYTHONPATH="$root:$root/vendor/disco_rl" JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export XLA_FLAGS=--xla_gpu_enable_command_buffer= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64
cfg=configs/intrinsic_asterix_mean_penalty_10m.json

stage() {
    echo "$1" > "$out/stage"
    echo "$(date -u +%FT%TZ) $1"
}

stage preflight
if [[ ! -f "$out/preflight.json" ]]; then
    "$python_bin" scripts/asterix_mean_penalty_preflight.py --config "$cfg" --output "$out/preflight.json" > "$out/preflight.log" 2>&1
fi
stage discovery
if [[ ! -f "$out/discovery/result.json" ]]; then
    "$python_bin" -m disco_experiments.asterix_intrinsic_discover --config "$cfg" --output "$out/discovery" --durable "$durable/discovery" >> "$out/discovery.log" 2>&1
fi
verify=( "$python_bin" -m disco_experiments.asterix_intrinsic_verify --config "$cfg" --baseline "$baseline" --discovery "$out/discovery" )
"${verify[@]}" --output "$out/discovery" --discovery-only > "$out/verify_discovery.log" 2>&1
stage replay_probe
if [[ ! -f "$out/replay_probe.json" ]]; then
    "$python_bin" scripts/asterix_debug_reward.py --early "$out/discovery/first_evaluation.pkl" --late "$out/discovery/lifetime_0.pkl" --metadata-checkpoint "$out/discovery/checkpoint.pkl" --compare-mean --output "$out/replay_probe.json" > "$out/replay_probe.log" 2>&1
fi
constant=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["mean_matched_constant"])' "$out/replay_probe.json")
for condition in learned constant; do
    stage "$condition"
    args=()
    if [[ "$condition" == constant ]]; then args=( --constant-reward "$constant" ); fi
    if [[ ! -f "$out/$condition/result.json" ]]; then
        "$python_bin" -m disco_experiments.asterix_intrinsic_train --config "$cfg" --discovery "$out/discovery" --baseline "$baseline" --output "$out/$condition" --durable "$durable/$condition" "${args[@]}" >> "$out/$condition.log" 2>&1
    fi
    "${verify[@]}" --output "$out/$condition" > "$out/verify_$condition.log" 2>&1
done
stage archive
(
    cd "$out"
    find discovery learned constant -type f ! -name '.lock' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum preflight.json replay_probe.json >> SHA256SUMS
    sha256sum -c SHA256SUMS --quiet
)
archive="$(dirname "$out")/pilot_verified.tgz"
tar -czf "$archive" -C "$out" SHA256SUMS preflight.json replay_probe.json discovery learned constant discovery.log learned.log constant.log
cp "$archive" "$durable/pilot_verified.tgz"
sha256sum "$archive" "$durable/pilot_verified.tgz" > "$out/archive_hashes"
[[ $(cut -d' ' -f1 "$out/archive_hashes" | sort -u | wc -l) -eq 1 ]]
stage complete
