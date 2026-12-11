# Reproduce the investigation without Runpod

The three original trained checkpoints and results are preserved in `results/atari/seed0`, `seed1` and `seed2`. The analysis never calls learner_step, an optimizer update, or apply_updates. New environment steps are evaluation only. Temporary action interventions do not modify a checkpoint, rewards, observations' representation or learning rule.

Local runtime used: `/private/tmp/disco-sokoban-native/bin/python`, with JAX 0.6.2, Haiku 0.0.14, Gymnasium 1.4.0 and ALE-py 0.12.1. ALE-py was installed in isolated `/private/tmp/disco-atari-probe-deps`; the original training environment was not modified. See the original Atari runtime record for the official source commit and weight hash. Native CPU evaluations match all 384 saved GPU episode scores exactly.

```bash
python3 -m diagnostics.atari_investigate_stats --source results/atari --out results/atari_investigation
export JAX_PLATFORMS=cpu
export PYTHONPATH=/private/tmp/disco-atari-probe-deps:.
export JAX_COMPILATION_CACHE_DIR=/private/tmp/disco-atari-investigation-cache
ATARI_PROBE_PYTHON=/private/tmp/disco-sokoban-native/bin/python
"$ATARI_PROBE_PYTHON" -m diagnostics.atari_frozen_probe --out results/atari_investigation/frozen
"$ATARI_PROBE_PYTHON" -m diagnostics.atari_target_probe --out results/atari_investigation --seeds 0 1 2 --gradients
python3 -m diagnostics.atari_mc_probe --root results/atari_investigation
MPLCONFIGDIR=/private/tmp/disco-atari-investigate-report-mpl python3 -m diagnostics.atari_investigation_report --out results/atari_investigation
```

Frozen evaluations use 64 episodes/case, 9 crossed final-policy/action-RNG cases, 3 reconstructed initial-policy cases, 6 behavior-intervention cases and 2 controls: 20 cases/1280 complete episodes. Completed case summaries are reused when rerunning; choose a new output root for an independent repetition. The original emulator seed bank is reused deliberately to verify GPU parity and compare controls. Different action-sampling seeds across the crossed cases do not make them independent training runs.

The target probe uses the saved checkpoint lifetime/meta/normalization state separately for each native 28x64 batch and discards returned state. It examines an opening window and the first contiguous reward-containing window. The latter is selected to contain reward and is not an unbiased sampling of all training data. Gradient attribution is evaluated once per seed on that window and validated against the unchanged official combined loss. It does not measure an applied optimizer step.

The MC analysis reconstructs complete returns from the frozen episode traces, validates masks/reward/action alignment for each target window and resamples whole episodes for confidence intervals. It takes no additional model inference or environment steps. Original intermediate training checkpoints, replay buffers and emulator state were not retained, so these probes cannot recover the actual historical batches or provide exact training continuation.
