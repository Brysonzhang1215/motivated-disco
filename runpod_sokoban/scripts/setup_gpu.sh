#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -d vendor/disco_rl/.git ]; then
  source=vendor/official_disco.bundle
  if [ ! -f "$source" ]; then
    source=https://github.com/google-deepmind/disco_rl.git
  fi
  git clone "$source" vendor/disco_rl
fi
git -C vendor/disco_rl checkout --detach 9059a29f7121d60948f25ef165e08e050e9399c8
python3 -m venv /opt/disco-venv
/opt/disco-venv/bin/python -m pip install --upgrade pip
/opt/disco-venv/bin/python -m pip install -r requirements.txt
if [ -f vendor/wheels/jumanji-1.1.1-py3-none-any.whl ]; then
  /opt/disco-venv/bin/python -m pip install vendor/wheels/jumanji-1.1.1-py3-none-any.whl
else
  /opt/disco-venv/bin/python -m pip install jumanji==1.1.1
fi
/opt/disco-venv/bin/python -m pip install --no-deps --no-build-isolation ./vendor/disco_rl
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PWD"
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
/opt/disco-venv/bin/python -m pytest -q tests/test_two_box_stage.py
/opt/disco-venv/bin/python -u scripts/verify_gpu.py
/opt/disco-venv/bin/python -u scripts/run_gpu.py
