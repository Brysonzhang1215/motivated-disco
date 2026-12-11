# Reproduce the experiments

Use a Runpod Linux GPU worker with Python 3.12 and CUDA 12.8 with cuDNN 9.10 available to JAX. Run the commands below from the repository root. Check that results have been verified and copied off the worker before stopping it.

## Fetch the released update rule

```bash
git clone https://github.com/google-deepmind/disco_rl.git vendor/disco_rl
git -C vendor/disco_rl checkout --detach 9059a29f7121d60948f25ef165e08e050e9399c8
```

## Asterix

```bash
python3.12 -m venv .venv-asterix
.venv-asterix/bin/python -m pip install -r requirements-asterix.txt
PYTHON_BIN="$PWD/.venv-asterix/bin/python" \
  ASTERIX_OUTPUT="$PWD/runs/asterix-10m" bash scripts/run_asterix_10m.sh
```

The script verifies the environment before training and reloads the saved policy after training. The continuation scripts [20M](../scripts/run_asterix_20m.sh), [40M](../scripts/run_asterix_40m.sh) and [100M](../scripts/run_asterix_100m.sh) take the previous full run directory via `ASTERIX_RESUME` and a separate output directory via `ASTERIX_OUTPUT`.

To rerun the intrinsic-reward pilot after the 10M baseline finishes, use the same image and pass a separate output directory and persistent backup location.

```bash
PYTHON_BIN="$PWD/.venv-asterix/bin/python" \
  ASTERIX_BASELINE="$PWD/runs/asterix-10m" \
  ASTERIX_OUTPUT="$PWD/runs/asterix-intrinsic" \
  ASTERIX_DURABLE=/workspace/disco-backups/asterix-intrinsic \
  bash scripts/run_asterix_mean_penalty.sh
```

## Sokoban

Install the CUDA environment used by the [two-box GPU harness](../runpod_sokoban/requirements.txt).

```bash
python3.12 -m venv .venv-sokoban
.venv-sokoban/bin/python -m pip install -r runpod_sokoban/requirements.txt jumanji==1.1.1
JAX_PLATFORMS=cuda .venv-sokoban/bin/python -c 'import jax; print(jax.devices())'
```

The [one-box configuration](../configs/intrinsic_one_box.json) runs discovery before the fresh-agent comparison.

```bash
PYTHONPATH=.:vendor/disco_rl JAX_PLATFORMS=cuda \
  .venv-sokoban/bin/python -m disco_experiments.intrinsic_experiment \
  --config configs/intrinsic_one_box.json --output runs/intrinsic-one-box --phase all
```

Run the [fixed two-box comparison](../configs/intrinsic_two_box_minimal.json) on a worker with enough GPU memory for three concurrent arms. The original run used an H100 80 GB.

```bash
RUNPOD_PYTHON="$PWD/.venv-sokoban/bin/python" bash scripts/run_intrinsic_scale.sh \
  runs/two-box-comparison runs/two-box-discovery
```

## DoorKey

```bash
python3.12 -m venv .venv-doorkey
.venv-doorkey/bin/python -m pip install -r requirements-doorkey.txt
PYTHON_BIN="$PWD/.venv-doorkey/bin/python" \
  DOORKEY_OUTPUT="$PWD/runs/doorkey-20m" bash scripts/run_doorkey_20m.sh
```

The [run configuration](../configs/disco103_doorkey_5x5_20m.json) specifies the fully observable 5×5 task. The script checks dynamics against native MiniGrid before training.

## Archived experiments

Historical runners may need the parent checkpoint, an earlier dataset or an intermediate diagnostic artifact identified in their reports. The published results document the measured runs and provide the small files needed to inspect their conclusions.
