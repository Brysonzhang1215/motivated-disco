#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=9059a29f7121d60948f25ef165e08e050e9399c8
if [ ! -d vendor/disco_rl/.git ]; then
  git clone https://github.com/google-deepmind/disco_rl.git vendor/disco_rl
  git -C vendor/disco_rl checkout --detach "$revision"
fi
actual=$(git -C vendor/disco_rl rev-parse HEAD)
if [ "$actual" != "$revision" ]; then
  echo "Upstream revision differs from the tested pin. Use a fresh clone at $revision."
  exit 1
fi
git -C vendor/disco_rl diff --exit-code --quiet
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation ./vendor/disco_rl
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
