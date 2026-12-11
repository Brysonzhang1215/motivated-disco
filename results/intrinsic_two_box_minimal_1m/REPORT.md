# Further discovery of Disco103 on two-box Sokoban

Each method trained three fresh agents from paired policy seeds. Each agent took exactly 1,000,000 physical moves on the same two-box puzzle. Each final score pools 3,072 sampled-policy episodes across three seeds and eight action-sampling banks. A solve earns +10 and an episode lasts at most 120 moves.

| Method | Training puzzle | 128 held-out layouts |
|---|---:|---:|
| Released Disco103 | 3,069/3,072 (99.90%) | 35/3,072 (1.14%) |
| Further-discovered Disco103 | 3,072/3,072 (100.00%) | 61/3,072 (1.99%) |
| Learned intrinsic reward | 2,789/3,072 (90.79%) | 80/3,072 (2.60%) |
| Fresh agent | 168/3,072 (5.47%) | 87/3,072 (2.83%) |

Relative to Released Disco103, further-discovered Disco103 scored +0.10 percentage points on the training puzzle and +0.85 points on held-out layouts.

Relative to Learned intrinsic reward, further-discovered Disco103 scored +9.21 percentage points on the training puzzle and -0.62 points on held-out layouts.

## Paired seed results

Each cell contains the number solved out of 1,024 episodes. Each held-out bank evaluates every layout once.

| Seed | Released fixed | Further Disco fixed | Intrinsic fixed | Released held-out | Further Disco held-out | Intrinsic held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1021 | 1024 | 946 | 12 | 21 | 23 |
| 1 | 1024 | 1024 | 910 | 16 | 18 | 29 |
| 2 | 1024 | 1024 | 933 | 7 | 22 | 28 |

![Training curves and final seed-level solve rates](comparison.png)

The upper panels use the same 128 sampled episodes per task and seed at every checkpoint. The final table and lower panels use eight separate banks shared by all methods.

## What changed between 25,000 and 1,000,000 moves

These evaluations reuse the same action draws at both budgets, with 384 episodes per cell. The 25,000-move checkpoint is the first complete collection at or above that threshold.

| Method | Training puzzle at 25k | Training puzzle at 1M | Held-out at 25k | Held-out at 1M |
|---|---:|---:|---:|---:|
| Released Disco103 | 7.29% | 100.00% | 1.56% | 1.30% |
| Further-discovered Disco103 | 7.81% | 100.00% | 1.82% | 1.82% |
| Learned intrinsic reward | 8.07% | 90.62% | 2.08% | 2.08% |

## Discovery and transfer

| Locally adapted rule | Meta-updates | Agent updates during discovery | Discovery moves |
|---|---:|---:|---:|
| Further-discovered Disco103 | 1,024 | 10,240 | 5,913,870 |
| Learned intrinsic reward | 1,024 | 10,240 | 5,913,870 |

All discovery trajectories came from the training puzzle. During further discovery, the agent solved it 2341 times in the trajectories used for agent updates and 420 times in the trajectories used to evaluate those updates. The L2 change in the released rule weights was 3.3743. [Discovery history](discovery/discovery.json)

Released Disco103 used the published weights with the real +10 solve reward. Further-discovered Disco103 started from those exact weights, kept the original input channels and network, and optimized the released policy-gradient objective, V-trace value function, entropy regularizers, target means and target-policy KL on the same real reward. The intrinsic arm used the saved 10-update reward generator and rule. Its lifetime critic used real returns and its Disco rule received generated rewards.

Both discovery runs used 128 lifetimes, 8 rounds per lifetime, and 10 agent updates per round. Each update used 32 trajectories of 15 transitions. The intrinsic system collected 32 grading slots per stream with the updated policy. Further discovery matched the physical moves in every round and sampled its grading trajectories with the pre-update policy, as in the released notebook.

All nine fresh-agent training runs and final evaluations used the same Runpod NVIDIA H100 80GB HBM3. The frozen rules shared an agent architecture, optimizer, learning rate (0.0003), two actor streams, 28-step trajectories, and uniform replay (batch 64, capacity 1,024). Each complete collection triggered one agent update once replay had 64 trajectories. Resets and evaluations were excluded from the move budget.

| Fresh-agent updates during the 1M moves | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Released Disco103 | 19,450 | 19,849 | 20,342 |
| Further-discovered Disco103 | 19,111 | 19,604 | 19,607 |
| Learned intrinsic reward | 18,082 | 18,014 | 18,009 |

A reset occupies a collection slot. Agents that finished episodes in fewer moves could complete more collections and learner updates within the same physical-move budget.

## Success during training

These counts include all completed training episodes across all three seeds, including early exploration.

| Method | Solved training episodes | Completed training episodes | Solve rate |
|---|---:|---:|---:|
| Released Disco103 | 336,807 | 345,230 | 97.56% |
| Further-discovered Disco103 | 262,476 | 271,330 | 96.74% |
| Learned intrinsic reward | 11,389 | 35,184 | 32.37% |

Each discovery condition contributed one learned rule. Three fresh-agent seeds measure variability for those fixed rules. The training distribution contained one puzzle, and the held-out evaluation used the same 128 validation layouts for every method.

The verification pass reloaded every final policy and its full training checkpoint, checked finite learner state and the exact move and update counters, and reproduced all per-bank solve counts from the saved weights.

[Counts, learning curves, discovery costs and policy digests](comparison.json)
