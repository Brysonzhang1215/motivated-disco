# Original Disco103 Catch notebook

Executed the pinned DeepMind `colabs/eval.ipynb` on its default 8×8 Catch task.
Seed 0; original MLP512×512/action-LSTM128, frozen released Disco103 weights,
learning rate 0.01, batch 64, two actor streams, rollout length 29 and replay
capacity 1024. Completed 1,000 iterations and 969 updates.

Independent sampled-policy evaluation over 1,024 episodes with the same fresh
evaluation RNG: **140/1024 (13.7%) before training →
1024/1024 (100.0%) after training**.

All learner values finite: True. Parameter change
L2: 109.9508. Runtime including imports and evaluation: 444.1s.

Upstream source is unchanged. `notebook_changes.diff` records runtime changes:
use the local pinned installation/weight file, copy initial parameters and retain
scalar metrics instead of large per-transition target logs. Training math,
collection cadence, replay and hyperparameters are unchanged. Evaluation and
artifact saving are added after the notebook. This is one seed on Catch.

![Learning curve](learning_curve.png)
