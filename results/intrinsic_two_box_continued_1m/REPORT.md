# Further discovery of Disco103 on two-box Sokoban

Each method trained three fresh agents from paired policy seeds. Each agent took exactly 1,000,000 physical moves on the same two-box puzzle. Each final score pools 3,072 sampled-policy episodes across three seeds and eight action-sampling banks. A solve earns +10 and an episode lasts at most 120 moves.

| Method | Training puzzle | 128 held-out layouts |
|---|---:|---:|
| Released Disco103 | 3,045/3,072 (99.12%) | 21/3,072 (0.68%) |
| Further-discovered Disco103 | 593/3,072 (19.30%) | 98/3,072 (3.19%) |
| Learned intrinsic reward | 3,071/3,072 (99.97%) | 38/3,072 (1.24%) |
| Fresh agent | 168/3,072 (5.47%) | 87/3,072 (2.83%) |

Relative to Released Disco103, further-discovered Disco103 scored -79.82 percentage points on the training puzzle and +2.51 points on held-out layouts.

Relative to Learned intrinsic reward, further-discovered Disco103 scored -80.66 percentage points on the training puzzle and +1.95 points on held-out layouts.

## Paired seed results

Each cell contains the number solved out of 1,024 episodes. Each held-out bank evaluates every layout once.

| Seed | Released fixed | Further Disco fixed | Intrinsic fixed | Released held-out | Further Disco held-out | Intrinsic held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1004 | 207 | 1024 | 1 | 35 | 5 |
| 1 | 1024 | 197 | 1023 | 3 | 31 | 13 |
| 2 | 1017 | 189 | 1024 | 17 | 32 | 20 |

![Training curves and final seed-level solve rates](comparison.png)

The upper panels use the same 128 sampled episodes per task and seed at every checkpoint. The final table and lower panels use eight separate banks shared by all methods.

## What changed between 25,000 and 1,000,000 moves

These evaluations reuse the same action draws at both budgets, with 384 episodes per cell. The 25,000-move checkpoint is the first complete collection at or above that threshold.

| Method | Training puzzle at 25k | Training puzzle at 1M | Held-out at 25k | Held-out at 1M |
|---|---:|---:|---:|---:|
| Released Disco103 | 6.77% | 98.96% | 1.82% | 1.04% |
| Further-discovered Disco103 | 7.81% | 20.83% | 2.08% | 1.82% |
| Learned intrinsic reward | 6.77% | 100.00% | 1.82% | 0.26% |

## Discovery and transfer

| Locally adapted rule | Meta-updates | Agent updates during discovery | Discovery moves |
|---|---:|---:|---:|
| Further-discovered Disco103 | 1,024 | 10,240 | 455,041 |
| Learned intrinsic reward | 1,024 | 10,240 | 455,041 |

All discovery trajectories came from the training puzzle. During further discovery, the agent solved it 155 times in the trajectories used for agent updates and 44 times in the trajectories used to evaluate those updates. The L2 change in the released rule weights was 3.2587. [Discovery history](discovery/discovery.json)

Released Disco103 used the published weights with the real +10 solve reward. Further-discovered Disco103 started from those exact weights, kept the original input channels and network, and optimized the released policy-gradient objective, V-trace value function, entropy regularizers, target means and target-policy KL on the same real reward. The intrinsic arm used the saved 10-update reward generator and rule. Its lifetime critic used real returns and its Disco rule received generated rewards.

The discovery conditions shared 128 fresh lifetimes, four streams, the physical-action count of every one of the 1,024 meta-updates, and ten differentiated agent updates per meta-update. The further-discovery run used the external critic from the public example with the shared 0.997 episode discount, 0.0001 rule learning rate and 1.0 gradient-norm clip. Its validation trajectories used the pre-update behaviour policy as in the release. The intrinsic system used its own outer critic and post-update behaviour policy. Only move counts from the intrinsic run were used to allocate further-discovery experience.

All nine fresh-agent training runs and final evaluations used the same Runpod NVIDIA H100 80GB HBM3. The frozen rules shared an agent architecture, optimizer, learning rate (0.0003), two actor streams, 28-step trajectories, and uniform replay (batch 64, capacity 1,024). Each complete collection triggered one agent update once replay had 64 trajectories. Resets and evaluations were excluded from the move budget.

| Fresh-agent updates during the 1M moves | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Released Disco103 | 19,352 | 19,938 | 19,855 |
| Further-discovered Disco103 | 17,990 | 17,989 | 17,990 |
| Learned intrinsic reward | 18,785 | 18,870 | 19,005 |

A reset occupies a collection slot. Agents that finished episodes in fewer moves could complete more collections and learner updates within the same physical-move budget.

## Success during training

These counts include all completed training episodes across all three seeds, including early exploration.

| Method | Solved training episodes | Completed training episodes | Solve rate |
|---|---:|---:|---:|
| Released Disco103 | 309,638 | 317,435 | 97.54% |
| Further-discovered Disco103 | 3,261 | 27,522 | 11.85% |
| Learned intrinsic reward | 161,129 | 178,267 | 90.39% |

Each discovery condition contributed one learned rule. Three fresh-agent seeds measure variability for those fixed rules. The training distribution contained one puzzle, and the held-out evaluation used the same 128 validation layouts for every method.

The verification pass reloaded every final policy and its full training checkpoint, checked finite learner state and the exact move and update counters, and reproduced all per-bank solve counts from the saved weights.

[Counts, learning curves, discovery costs and policy digests](comparison.json)
