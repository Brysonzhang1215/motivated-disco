# Early termination on proven two-box deadlocks

The early-stop policies solved 174/3072 (5.7%) on the original fixed puzzle. The paired control solved 159/3072 (5.2%), and the initial policies solved 174/3072 (5.7%). Training yielded 244 wins with early stopping and 76 with the control (3.21×).

## Original-environment evaluation

Each cell counts solves out of 1,024 episodes on the same fixed puzzle and paired action-sampling RNG. The three rows use independent training seeds. The early-stop column uses the final 50k-step checkpoint. Development evaluations used different RNG.

| Seed | Initial | 120-step control | Early stop | Early stop at 870 updates | Paired gains / losses vs control at 50k |
|---|---:|---:|---:|---:|---:|
| 0 | 49 | 53 | 49 | 50 | 4 / 8 |
| 1 | 55 | 52 | 58 | 55 | 8 / 2 |
| 2 | 70 | 54 | 67 | 71 | 26 / 13 |

Greedy fixed-board success by seed was [0.0, 0.0, 0.0] for early stopping and [0.0, 0.0, 0.0] for the control. The original evaluation records +10 per solve. On the 128 held-out layouts, four stochastic repeats per layout and three seeds gave 40/1536 solves with early stopping, 39/1536 with the control and 37/1536 at initialization.

![Training and evaluation curves](curves.png)

## Did the policies learn to avoid the fatal move?

In 1,432 previously recorded at-risk decisions (574 distinct four-frame observations), every policy saw exactly the same states. Each still allowed a solution within the remaining time and had at least one move that made it permanently impossible. The mean probability assigned to such a move was 29.86% before training, 29.51% after control training and 29.52% after early-stop training. Uniform action sampling would give 29.54%. These histories came from the untrained seed-0 policy. This is a comparison of action choice conditional on a common set of positions.

## Interaction and optimization

| Seed | Control physical steps / updates | Early physical steps / updates | Early deadlocks | Timeouts | Training solves, control → early |
|---|---:|---:|---:|---:|---:|
| 0 | 50024 / 870 | 50041 / 885 | 1071 | 104 | 24 → 81 |
| 1 | 50021 / 870 | 50045 / 886 | 1148 | 85 | 29 → 74 |
| 2 | 50023 / 870 | 50026 / 886 | 1110 | 127 | 23 → 89 |

The control completed 1300 training episodes. The variant completed 3889, including 3329 early failures and 316 natural timeouts. Extra reset transitions account for the small update-count difference at the same physical-step budget. The separate 870-update checkpoints isolate that difference. Replayed solving transitions totaled 2,231 in the control and 7,082 in the variant.

| Metric | Control | Early stop |
|---|---:|---:|
| Solving-action target log-probability lift | 0.0234628 | -0.00175478 |
| Solving-action log-probability change after update | -0.000530467 | -0.000396431 |
| Policy entropy | 1.36441 | 1.37541 |
| Target entropy | 1.36459 | 1.37519 |
| Policy KL before to after | 0.000302875 | 0.000167389 |
| Policy loss | 0.0030442 | 0.0013593 |
| Prediction loss y | 0.15845 | 0.176333 |
| Prediction loss z | 0.122549 | 0.140627 |
| Gradient norm | 0.343317 | 0.325987 |
| Parameter update norm | 0.0336216 | 0.0388018 |

The two solving-action metrics weight each interval by its replayed solving transitions. The other means weight intervals by optimizer updates. Full training histories include interval returns, corner deadlocks and terminal box counts. Evaluation JSONs include maximum boxes placed and the fraction of fixed-puzzle steps spent in irrecoverable states.

## Protocol and reproducibility

At the first move into an irrecoverable state the trial emits a normal zero-reward LAST with discount zero, immediately followed by the established nonphysical reset on the next call. The exact test uses the fixed-board reachability graph; all 6,875 reachable state labels agree with an independent geometric criterion on this puzzle (a box against the outer wall). Every evaluation used the original adapter, including its 120-step time limit. Tests verified the terminal observation, reward alignment, physical step count, solve, timeout and reset behavior.

Both conditions ran locally on the same CPU backend after Runpod declined placement. Native random initialization, frozen Disco103 weights, MLP architecture, LR 3e-4, external rewards and uniform replay were identical. No donor policy was used. The development curves use 128 sampled episodes per seed per point. Repetition reduces action-sampling noise on one fixed layout. Generalization evidence comes from the separate held-out layouts.

The predefined extension screen did not pass. The study stopped at 50k steps per seed and condition.

From the project root, use the experiment Python.

```sh
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 50000 --seeds 0 1 2 --out results/sokoban_early_stop/control
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --early-deadlock --steps 50000 --seeds 0 1 2 --out results/sokoban_early_stop/early
for seed in 0 1 2; do
  python -m diagnostics.local_sokoban diagnostics.sokoban_early_eval --seed "$seed"
  python -m diagnostics.local_sokoban diagnostics.sokoban_deadlock_choices --seed "$seed"
done
python -m diagnostics.sokoban_early_report
```

[Predeclared protocol](PROTOCOL.md) · [Numeric comparison](comparison.json) · Independent evaluation (run archive) · Transition tests (run archive)
