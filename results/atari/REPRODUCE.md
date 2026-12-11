# Actual Atari diagnostic

Game: ALE/SpaceInvaders-v5. Observations: 128 RAM bytes divided by 255, four stacked frames (512 floats). Actions: minimal 6-action set. Frame skip 4; sticky-action probability 0.25; native unclipped external reward; full-game terminal; no FIRE/no-op/life-loss wrapper. This is a RAM diagnostic with the original MLP, not the published pixel-Atari benchmark.

Training: original released Agent/get_settings_disco with LR 3e-4, official frozen 42-tensor Disco103 rule, MLP 512x512/action-model LSTM 128 and all heads; 28 transitions plus bootstrap; actor batch 8; uniform FIFO replay of 1024 trajectories; learner batch 64; one update per collection after 64 trajectories. Each of three seeds has a 500k real agent-decision budget, excluding dummy resets. Actual emulatorframes are measured separately. Agent parameters start fresh. Meta-parameters remain frozen; native meta-state evolves during training.

Evaluate 32 development episodes before training and at 100k/250k/500k decisions. Final evaluation uses 64 separate emulator seeds per policy and training seed, comparing random, always-FIRE, untrained sampled policy and trained sampled policy. The development and final seed banks do not overlap. No best-checkpoint selection. Report confidence intervals per training seed and do not treat evaluation episodes as independent training runs.

Runpod saved runtime: `/workspace/disco-diagnostics/venv/bin/python`, with isolated extra dependencies in `/workspace/disco-atari/deps`. Installed versions: Gymnasium 1.4.0, ALE-py 0.12.1, Farama-notifications 0.0.6; original JAX/Haiku/RLAX packages remain unchanged. Source/weight hashes and runtime versions are recorded in runtime.json. This conversation's diagnostics directory is copied to `/workspace/disco-atari/diagnostics`; original package remains at `/workspace/disco-sokoban`.

```bash
cd /workspace/disco-atari
export PYTHONPATH=/workspace/disco-atari/deps:/workspace/disco-atari:/workspace/disco-sokoban
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64
export JAX_COMPILATION_CACHE_DIR=/tmp/disco-atari-cache MPLCONFIGDIR=/tmp/disco-atari-mpl
ATARI_PYTHON=/workspace/disco-diagnostics/venv/bin/python
"$ATARI_PYTHON" -m pytest -q diagnostics/test_atari_env.py
"$ATARI_PYTHON" -m diagnostics.atari_train --out results/atari --steps 500000 --seeds 0 1 2
"$ATARI_PYTHON" -m diagnostics.atari_provenance
"$ATARI_PYTHON" -m diagnostics.atari_report --out results/atari
```

Existing completed results are skipped; incomplete output is preserved and requires a separate output root for a fresh run. Checkpoints include learner/optimizer/meta-state but are not exact emulator/replay resumptions. All scores, processed steps and completion status in REPORT.md must come from saved results rather than the intended budget above.
