#!/usr/bin/env bash
# Continue the original seed-0 learner from 8M to 20M total moves on Runpod.
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${RUNPOD_PYTHON:-/opt/disco-20m/bin/python}"
config=configs/disco103_one_box_random_20m.json
output=results/disco103_one_box_random_20m
mkdir -p "$output"
exec 9>/tmp/disco-onebox-seed0-20m.lock
flock -n 9
trap 'status=$?; echo "$status" > "$output/exit_code"' EXIT
echo running > "$output/exit_code"
"$python_bin" -u scripts/continue_one_box_run.py \
    --parent results/disco103_one_box_random_8m --output "$output" --config "$config" \
    > "$output/continuation_setup.log" 2>&1
"$python_bin" -u -m disco_experiments.intrinsic_scale \
    --arm disco103 --seed 0 --steps 20000000 --config "$config" --output "$output" \
    > "$output/disco103_seed0.log" 2>&1
"$python_bin" -u -m disco_experiments.one_box_report --config "$config" --output "$output" \
    > "$output/verification.log" 2>&1
"$python_bin" - <<'PY'
import hashlib
import json
from pathlib import Path

out = Path("results/disco103_one_box_random_20m")
checksums = {}
for path in sorted(out.rglob("*")):
    if path.is_file() and path.name not in {"SHA256SUMS.json", "exit_code", "supervisor.log", ".lock"}:
        checksums[str(path.relative_to(out))] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
(out / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2) + "\n")
print("Training, checkpoint verification and final evaluation complete.", flush=True)
PY
