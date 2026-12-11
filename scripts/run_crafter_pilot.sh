#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/vendor/disco_rl"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python_bin="${CRAFTER_PYTHON:-/opt/crafter-pilot/bin/python}"
if [ "${1:-}" = controlled ]; then
    shift
    exec "$python_bin" -u -c 'from disco_experiments.crafter_controlled import main; main()' "$@"
fi
exec "$python_bin" -u -c 'from disco_experiments.crafter_pilot import main; main()' "$@"
