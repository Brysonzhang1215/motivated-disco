# Disco103 on the original fixed two-box puzzle

Three independently initialized Disco103 agents learned to solve the original fixed puzzle after practising from positions along a solution. Evaluation used the original board, starting position, four actions, sparse +10 terminal reward and 120-step limit.

| Training | Seed | Physical steps | Updates | Fixed solves / 1,024 | Greedy fixed solve | Held-out solves / 1,024 |
|---|---:|---:|---:|---:|---|---:|
| Original start | 0 | 300,040 | 5,374 | 413 | No | 27 |
| Original start | 1 | 300,023 | 5,373 | 112 | No | 29 |
| Original start | 2 | 300,021 | 5,448 | 1024 | Yes | 8 |
| Curriculum | 0 | 300,006 | 5,437 | 1024 | Yes | 20 |
| Curriculum | 1 | 300,030 | 5,885 | 1024 | Yes | 3 |
| Curriculum | 2 | 300,032 | 5,538 | 1024 | Yes | 19 |
| Original start · seed 0 extension | 0 | 500,047 | 9,322 | 1024 | Yes | 15 |

![Fixed-puzzle learning by seed](curves.png)

Each independent evaluation used eight fresh action-RNG banks. The fixed score repeats one board, and the held-out score covers 128 distinct layouts with eight repeats each. All three curriculum agents solved 1,024/1,024 fixed episodes and also solved greedily. Their matched untrained policies solved a total of 172/3,072 fixed episodes and 94/3,072 held-out episodes. The curriculum policies solved 42/3,072 held-out episodes.

### What changed during training

The agent network, frozen Disco103 weights, uniform replay, optimizer, agent learning rate of 0.0003 and sparse reward were shared. Every action in training was sampled from the current agent. There were no PPO parameters or action labels. The curriculum used reset boards selected along a known five-move solution. Up to 25k steps it sampled nearly finished positions most often. From 25k it sampled the five distances uniformly. At 75k it drew the full puzzle on half the resets. From 150k all new episodes started on the original board. The ordinary-start control used that board throughout. Frequent solves add reset slots, so update counts vary slightly at equal physical steps.

The first scheduled evaluations with at least 95% sampled success were at approximately 275k, 150k and 225k steps for curriculum seeds 0, 1 and 2, respectively. At 50k all three still looked weak. Those early snapshots underestimated what the learned rule could achieve on this layout.

### Recorded behavior

The seed-0 curriculum actor chose right, left, left, down, down, right, right from the original start, finishing in 7 moves for +10. The GIF was rendered from the observed environment states. [Replay](two_box.gif) · [Per-step observation trace and checkpoint hash](two_box.json)

On those exact observation histories, the probability of sampling that particular sequence was 0.0076% before learning and 95.21% after learning. Several other sequences can also solve the puzzle.

The ordinary-start seed-2 actor chose right, left, left, right, down, down, right and earned +10. The probability of that exact sequence rose from 0.0061% to 84.67%. [Original-start replay](plain_two_box.gif) · [Chosen-action probabilities](checks/plain_trace.json)

### Comparison at a similar update count

For each curriculum seed, the last scheduled evaluation at or below its control’s 300k update count gave 98.4% at 4,940 updates, 100.0% at 5,351 updates, 100.0% at 5,036 updates in seed order. These are 128-episode development scores. The two conditions have different numbers of terminal resets per physical step.

### Extra ordinary-start test

Original-start seed 0 reached 46.1% on the development bank at 300k, motivating a 500k test. The longer run restarted from the same initialization with identical settings, replay and RNG. All overlapping evaluation points, update counts and interval training solves matched exactly. Fresh final evaluation gave 1,024/1,024. This extension covers one training seed.

### Reproduce

Use the experiment Python and the Runpod project adapter. On the local project checkout use the prefix `python -m diagnostics.local_sokoban` before each module. On the training pod invoke modules with `python -m`.

```sh
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 300000 --seeds 0 1 2 --start-curriculum --out results/sokoban_start_curriculum/curriculum
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 300000 --seeds 0 1 2 --track-long --out results/sokoban_start_curriculum/plain
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 500000 --seeds 0 --track-long --out results/sokoban_start_curriculum/plain500
python -m diagnostics.local_sokoban diagnostics.sokoban_confirm_learned results/sokoban_start_curriculum/{curriculum,plain,plain500}/fixed_two* --out results/sokoban_start_curriculum/checks
python -m diagnostics.local_sokoban diagnostics.sokoban_demonstration results/sokoban_start_curriculum/curriculum/fixed_two__disco__mlp__0.0003__seed0__sparse__explicit__start_curriculum/policy.pkl fixed_two results/sokoban_start_curriculum/two_box
python -m diagnostics.sokoban_start_report
```

Runpod used one RTX PRO 4500 Blackwell. The final results, policy files, independent evaluations and demo are saved locally. The checkpoint source directories on the network volume are under `/workspace/disco-sokoban-starts/results`. Environment tests (run archive)
