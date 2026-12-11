#!/bin/bash
set -euo pipefail
cd /workspace/disco-replay-staleness
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/workspace/disco-replay-staleness:/workspace/disco-sokoban
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export JAX_COMPILATION_CACHE_DIR=/tmp/replay-staleness-jax-cache MPLCONFIGDIR=/tmp/replay-staleness-mpl
PY=/workspace/disco-diagnostics/venv/bin/python
mkdir -p results/replay_staleness
$PY -m pytest -q diagnostics/test_replay_sampling.py diagnostics/test_transitions.py diagnostics/test_learning_contract.py > results/replay_staleness/tests.log 2>&1
$PY -u -m diagnostics.replay_staleness --task fixed_two
$PY -u -m diagnostics.replay_staleness --task randomized_two
$PY -u -m diagnostics.replay_extend
$PY -u -m diagnostics.replay_report --root results/replay_staleness > results/replay_staleness/summary.log
date -u > results/replay_staleness/COMPLETE
