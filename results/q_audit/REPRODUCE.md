# Reproduce the frozen Q audit

Runtime: existing `/workspace/disco-diagnostics/venv/bin/python` on the preserved Runpod network volume; Python 3.12.3, JAX 0.6.2, RLAX 0.1.7. Source and dependency provenance is recorded in runtime.json and the earlier replay study's runtime-freeze.txt. Mount volume `archived` at `/workspace`; original checkpoints remain in `/workspace/disco-replay-staleness/results/replay_staleness` and original package/data in `/workspace/disco-sokoban`.

Run from `/workspace/disco-q-audit`, with this conversation's diagnostics directory copied there and `data` linked to `/workspace/disco-sokoban/data`.

```bash
export PYTHONPATH=/workspace/disco-q-audit:/workspace/disco-sokoban
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64
export MPLCONFIGDIR=/tmp/disco-q-audit-mpl
Q_PYTHON=/workspace/disco-diagnostics/venv/bin/python
"$Q_PYTHON" -m diagnostics.q_provenance --out results/q_audit
"$Q_PYTHON" -m pytest -q diagnostics/test_q_math.py diagnostics/test_transitions.py > results/q_audit/tests.txt
"$Q_PYTHON" -m diagnostics.q_trajectories --out results/q_audit --episodes 512
"$Q_PYTHON" -m diagnostics.q_branches --out results/q_audit --repeats 128
"$Q_PYTHON" -m diagnostics.q_counterfactual --out results/q_audit
"$Q_PYTHON" -m diagnostics.q_trajectories --out results/q_audit --resummarize
"$Q_PYTHON" -m diagnostics.q_history
"$Q_PYTHON" -m diagnostics.q_provenance --out results/q_audit --final
"$Q_PYTHON" -m diagnostics.q_audit_report --out results/q_audit --runtime results/q_audit/runtime.json
```

The collectors take five consecutive native 28-transition windows under each frozen policy, so each stream's first episode reaches its actual terminal at or before 120 physical steps. Meta evaluations use native 28x64 shapes. The training adapter's explicit reset behavior and terminal observations are preserved, but only the first complete physical episode enters MC calibration. Initial policies reproduce the replay study's seeded initialization; all trained policies come from uniform replay. No learner or optimizer update is called. Trajectory and branch seeds are explicit in their scripts and independent of prior reported evaluations.

Existing summary files cause completed cases to be skipped; use a separate output directory for an independent rerun. The `--resummarize` option reads saved NPZ only and does not collect or evaluate a policy. Counterfactual sample_success_batch files are selected to include terminal rewards, may overlap sample_batch, and must not be treated as independent unbiased samples. Case-level data include complete arrays, per-episode errors, raw logits/probabilities, return masks, and source/checkpoint hashes.

All training-budget points and optimizer histories in the report were executed in the earlier replay study. This audit neither trains nor changes replay. Q interventions apply only to temporary function inputs and never persist to a checkpoint.
