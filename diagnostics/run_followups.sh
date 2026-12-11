#!/bin/bash
set -euo pipefail
cd /workspace/disco-diagnostics
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/workspace/disco-diagnostics:/workspace/disco-sokoban
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export JAX_COMPILATION_CACHE_DIR=/tmp/disco-diagnostic-jax-cache MPLCONFIGDIR=/tmp/disco-diagnostic-mpl
PY=/workspace/disco-diagnostics/venv/bin/python
$PY -m pytest -q diagnostics/test_transitions.py diagnostics/test_ppo.py diagnostics/test_learning_contract.py > results/diagnostics/followup_tests.log 2>&1
$PY -u -m diagnostics.disco --task fixed_one --lr .0003 --seeds 0 1 2 --steps 50000 --reset official
$PY -u -m diagnostics.disco --task fixed_one --lr .0003 --seeds 0 1 2 --steps 50000 --reward dense
$PY -u -m diagnostics.disco --task randomized_two --lr .0003 --seeds 0 1 2 --steps 50000 --encoder cnn
$PY -u -m diagnostics.disco --task fixed_two --lr .0003 --seeds 0 1 2 --steps 50000 --encoder cnn
$PY -u -m diagnostics.disco --task randomized_two --lr .0003 --seeds 0 1 2 --steps 50000 --reward dense
$PY -u -m diagnostics.extend
$PY -u -m diagnostics.probe
$PY -u -m diagnostics.provenance
$PY -u -m diagnostics.report > results/diagnostics/summary.log
date -u > results/diagnostics/ALL_COMPLETE
