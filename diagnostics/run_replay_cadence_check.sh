#!/bin/bash
set -euo pipefail
cd /workspace/disco-replay-staleness
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/workspace/disco-replay-staleness:/workspace/disco-sokoban
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export JAX_COMPILATION_CACHE_DIR=/tmp/replay-staleness-jax-cache MPLCONFIGDIR=/tmp/replay-staleness-mpl
PY=/workspace/disco-diagnostics/venv/bin/python
$PY -u -m diagnostics.replay_staleness --task fixed_two --fresh 0 2 --collections 1 --out results/replay_staleness/original_cadence
$PY -u -m diagnostics.replay_extend --root results/replay_staleness/original_cadence --tasks fixed_two --fresh 0 2 --collections 1
$PY -u -m diagnostics.replay_report --root results/replay_staleness/original_cadence --expected-runs 6 > results/replay_staleness/original_cadence/summary.log
date -u > results/replay_staleness/CADENCE_CHECK_COMPLETE
