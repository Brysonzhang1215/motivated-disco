# Disco103 training diagnosis

This folder is an additive diagnostic experiment. It does not modify `vendor/disco_rl`,
`runpod_sokoban/disco_experiments`, the saved 5M-step seed-0 baseline, or pretrained weights.

Pinned official source: `9059a29f7121d60948f25ef165e08e050e9399c8`.
Frozen Disco103 SHA256: `dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa`.

`env.py` subclasses the historical adapter. Default diagnostics use +10 only on completion,
zero otherwise; the historical dense reward is an explicit ablation. The historical explicit
reset transition is retained in primary comparisons. An immediate-reset variant exists only
to measure the wrapper difference. All controls use 4 stacked binary semantic frames,
up/right/down/left actions, 120-step timeouts and the same board arrays.

`disco.py` invokes the official learner unchanged and reduces extra diagnostics on device.
Primary settings retain MLP512x512, action-LSTM128, full 600-way y/z heads, 601-bin Q,
official optimizer, 2 actors, 28 transitions, 64 replay trajectories and 1024 capacity.
Only the requested learning rate changes between primary Disco conditions.

`ppo.py` is a separately implemented clipped-PPO control: matching MLP512x512 torso,
scalar value head, 64 actors, 28 steps, 4 epochs, minibatch 256, Adam 3e-4, clip .2,
entropy .01, gamma .997 and GAE lambda .95. Equal physical-step budgets do not imply
identical optimization compute. PPO is a diagnostic control, not a tuned benchmark.

`networks.py` provides an optional separate 2xConv16/FC128 encoder experiment,
preserving every official Disco head and action model. Compare only at fixed LR 3e-4.

`audit.py` checks installed source against pinned Git objects and weights, targets,
parameter changes, gradients and diagnostic-only oracle successes. Oracle probes train
discarded learner copies and never supply demonstrations to experimental learners.

Run from a folder with `data/two_box/levels.npz`, with this parent and the existing
`runpod_sokoban` package root on PYTHONPATH. Run `python -m pytest diagnostics/test_*.py`
first. `reproduce_all.sh` runs the full diagnostic matrix, follow-ups, gated extensions, probes and verification. The archived primary `run_suite.sh` and separate `run_followups.sh` record the original staged execution. Fresh independent seeds are
0, 1, 2. Initial budgets are 50k physical steps, measured at 0, 10k, 25k and 50k.
Evaluation uses 128 sampled episodes per fixed task and all 128 held-out random boards;
training evaluation uses all 256 training boards. Fixed-task evaluation repeats the
training board and therefore measures memorization, not generalization. Evaluation RNG
is paired across checkpoints within a seed and separate from training RNG.

Deadlocks mean static wall-corner deadlocks only. More complex frozen configurations
are not detected by this metric. Solvability is verified by executing provided reverse
solutions; hints are excluded from observations and rewards.

Later checks are explicit one-factor experiments at LR 3e-4: immediate reset versus
explicit reset on fixed one-box, historical dense rewards versus sparse rewards on
fixed one-box and random two-box, and CNN versus MLP on fixed/random two-box.
They follow the initial completion-only matrix. `extend.py` chooses extensions from
measured early gains, reproduces the first 50k steps from the original seed rather
than resuming incomplete checkpoint state, and verifies the 50k evaluation exactly.

Replay-staleness follow-up: [protocol](REPLAY_STALENESS.md) and [measured report](../results/replay_staleness/REPORT.md).
