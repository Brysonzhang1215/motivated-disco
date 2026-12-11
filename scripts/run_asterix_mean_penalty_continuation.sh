#!/usr/bin/env bash
set -euo pipefail

# Run on the project's RTX 4090 with its existing global volume at /checkpoints.
work=/opt/asterix-penalty-continue
source_root="$work/source"
parent="$work/parent"
out="$work/out"
durable=/checkpoints/asterix-mean-penalty-20261124-20m
pilot=/checkpoints/asterix-mean-penalty-20261123-10m
base=/checkpoints/asterix-intrinsic-20261121-200m/source_verified.tgz
baseline=/checkpoints/asterix-20261121-seed0-10m
python_bin=/opt/asterix-venv/bin/python
mkdir -p "$out" "$parent" "$source_root"
exec 9>"$work/worker.lock"
flock -n 9
trap 'echo "$?" > "$out/exit_code"' EXIT

stage() {
    echo "$1" > "$out/stage"
    date -u "+%FT%TZ $1"
}

stage setup
test -d "$pilot"
test -f "$baseline/requirements.freeze.txt"
mkdir -p "$durable"
printf '%s  %s\n' \
    d67574c6705aa893a07188bbc3734e53994ebe3f76ab207a7e92108ebfd1afbc "$base" \
    2b4cf07ef2263478f3a3e32e0e3d9a246e3ad9a6241f3aa0b526f3fcd7dfed35 "$pilot/source_overlay.tgz" \
    9575abce8e4170caf85dd53b87f8bd1aff1adeaba0079536a993a9998a373e1d "$pilot/pilot_verified.tgz" \
    | sha256sum -c -
tar -xzf "$base" -C "$source_root"
tar -xzf "$pilot/source_overlay.tgz" -C "$source_root"
tar -xzf "$pilot/pilot_verified.tgz" -C "$parent" SHA256SUMS discovery
(cd "$parent" && awk '$2 ~ /^discovery\// {print}' SHA256SUMS | sha256sum -c - --quiet)
install -m 0644 "$work/asterix_continue_mean_penalty.py" "$source_root/scripts/"
mkdir -p "$out/runner"
cp "$work/asterix_continue_mean_penalty.py" "$work/run_asterix_mean_penalty_continuation.sh" "$out/runner/"
cp "$out/runner/"* "$durable/"
if [[ ! -x "$python_bin" ]]; then
    python3 -m venv /opt/asterix-venv
fi
"$python_bin" -m pip install --disable-pip-version-check -r "$baseline/requirements.freeze.txt" > "$work/install.log" 2>&1

cd "$source_root"
export PYTHONPATH="$source_root:$source_root/vendor/disco_rl" JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export XLA_FLAGS=--xla_gpu_enable_command_buffer= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64
converter=( "$python_bin" scripts/asterix_continue_mean_penalty.py )
paths=( --parent "$parent/discovery" --output "$out/discovery" )
cfg="$out/discovery/config.json"

stage restore
if [[ ! -f "$out/discovery/checkpoint.pkl" && -f "$durable/discovery/checkpoint_latest.json" ]]; then
    "$python_bin" - "$durable" "$out/discovery" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys

durable, output = map(Path, sys.argv[1:])
backup = durable / 'discovery'
latest = json.loads((backup / 'checkpoint_latest.json').read_text())
receipt = json.loads((durable / 'resume_provenance.json').read_text())
assert receipt['target'] == 20_000_000 and receipt['resumed_at'] == 10_000_000
assert receipt['resumed_at'] <= latest['physical_steps'] <= receipt['target']
filename = f"checkpoint_{latest['physical_steps']:09d}.pkl"
assert latest['file'] == filename
output.mkdir(parents=True, exist_ok=True)
temporary = output / 'restore.tmp'
shutil.copyfile(backup / filename, temporary)
assert hashlib.sha256(temporary.read_bytes()).hexdigest() == latest['sha256']
for name in ('config.json', 'manifest.json', 'progress.json', 'lifetime_0.pkl'):
    if (backup / name).is_file():
        shutil.copyfile(backup / name, output / name)
shutil.copyfile(durable / 'resume_provenance.json', output / 'resume_provenance.json')
temporary.replace(output / 'checkpoint.pkl')
PY
elif [[ ! -f "$out/discovery/checkpoint.pkl" || ! -f "$out/discovery/resume_provenance.json" ]]; then
    "${converter[@]}" reopen "${paths[@]}" --target 20000000
fi
cp "$out/discovery/resume_provenance.json" "$durable/resume_provenance.json"

stage discovery
if [[ ! -f "$out/discovery/result.json" ]]; then
    "$python_bin" -m disco_experiments.asterix_intrinsic_discover --config "$cfg" \
        --output "$out/discovery" --durable "$durable/discovery" >> "$out/discovery.log" 2>&1
fi
stage verify
"$python_bin" -m disco_experiments.asterix_intrinsic_verify --config "$cfg" --baseline "$baseline" \
    --discovery "$out/discovery" --output "$out/discovery" --discovery-only
stage replay
"${converter[@]}" review "${paths[@]}"
stage archive
(
    cd "$out"
    find discovery runner -type f ! -name '.lock' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum replay_probe.json discovery.log >> SHA256SUMS
    sha256sum -c SHA256SUMS --quiet
)
archive="$work/discovery_verified.tgz"
tar -czf "$archive" -C "$out" SHA256SUMS discovery runner replay_probe.json discovery.log
cp "$archive" "$durable/discovery_verified.tgz"
expected=$(sha256sum "$archive" | cut -d' ' -f1)
(cd "$durable" && printf '%s  discovery_verified.tgz\n' "$expected" | sha256sum -c -)
printf '%s  discovery_verified.tgz\n' "$expected" > "$durable/archive.sha256"
stage complete
