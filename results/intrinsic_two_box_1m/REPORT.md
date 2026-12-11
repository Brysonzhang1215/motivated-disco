# One million moves on two-box Sokoban

Each method trained three fresh agents from paired policy seeds. Each agent took exactly 1,000,000 physical moves on the same two-box puzzle. Each final score pools 3,072 sampled-policy episodes across three seeds and eight action-sampling banks. A solve earns +10 and an episode lasts at most 120 moves.

| Method | Training puzzle | 128 held-out layouts |
|---|---:|---:|
| Original Disco103 | 3,028/3,072 (98.57%) | 14/3,072 (0.46%) |
| Intrinsic · 2 updates | 178/3,072 (5.79%) | 94/3,072 (3.06%) |
| Intrinsic · 10 updates | 3,071/3,072 (99.97%) | 32/3,072 (1.04%) |
| Fresh agent | 168/3,072 (5.47%) | 87/3,072 (2.83%) |

Changing from two to ten agent updates per meta-update changed the final solve rate by +94.17 percentage points on the training puzzle and -2.02 points on held-out layouts.

## Paired seed results

Each cell contains the number solved out of 1,024 episodes. Each held-out bank evaluates every layout once.

| Seed | Disco103 fixed | Intrinsic (2) fixed | Intrinsic (10) fixed | Disco103 held-out | Intrinsic (2) held-out | Intrinsic (10) held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 980 | 61 | 1024 | 7 | 40 | 9 |
| 1 | 1024 | 51 | 1023 | 1 | 27 | 12 |
| 2 | 1024 | 66 | 1024 | 6 | 27 | 11 |

![Training curves and final seed-level solve rates](comparison.png)

The upper panels use the same 128 sampled episodes per task and seed at every checkpoint. The final table and lower panels use eight separate banks shared by all methods.

## What changed between 25,000 and 1,000,000 moves

These evaluations reuse the same action draws at both budgets, with 384 episodes per cell. The 25,000-move checkpoint is the first complete collection at or above that threshold.

| Method | Training puzzle at 25k | Training puzzle at 1M | Held-out at 25k | Held-out at 1M |
|---|---:|---:|---:|---:|
| Original Disco103 | 7.03% | 98.18% | 1.56% | 1.04% |
| Intrinsic · 2 updates | 8.07% | 6.77% | 2.08% | 2.08% |
| Intrinsic · 10 updates | 7.29% | 100.00% | 2.08% | 0.52% |

## Discovery and transfer

| Intrinsic rule | Meta-updates | Agent updates during discovery | Discovery moves |
|---|---:|---:|---:|
| Intrinsic · 2 updates | 1,024 | 2,048 | 195,033 |
| Intrinsic · 10 updates | 1,024 | 10,240 | 455,041 |

Both intrinsic systems started from the released Disco103 rule. The intrinsic LSTM read each transition’s external reward. The lifetime critic trained that generator through its effect on the agent. The rule and its outer critic used the generated reward. The original Disco103 baseline used the released rule with the external reward. Each rule and learned reward function was frozen during fresh-agent training.

All nine runs used the Runpod GPU. They shared the agent architecture, optimizer, learning rate (0.0003), two actor streams, 28-step trajectories, and uniform replay (batch 64, capacity 1,024). Each complete collection triggered one agent update once replay had 64 trajectories. When fewer than 56 moves remained, the agent used the remaining budget and the learner kept its last complete collection. Evaluation and reset slots were excluded from the training budget.

| Fresh-agent updates during the 1M moves | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Original Disco103 | 19,433 | 19,539 | 20,173 |
| Intrinsic · 2 updates | 17,982 | 17,981 | 17,982 |
| Intrinsic · 10 updates | 19,317 | 19,300 | 19,225 |

A reset occupies a collection slot. Agents that finished episodes in fewer moves could complete more collections and learner updates within the same physical-move budget.

The 2-update rule came from the prior discovery run. The two intrinsic conditions used one discovery seed and one resulting rule each. The 10-update condition also had more discovery experience. Training on a single layout and reusing the same 128 validation layouts limit generalization claims.

The 10-update discovery run resumed on the RTX 4090 after 10 saved lifetimes (80 meta-updates and 35,556 moves) on the Mac. The GPU completed the remaining 118 lifetimes.

The verification pass reloaded every final policy and its full training checkpoint, checked finite learner state and the exact move and update counters, and reproduced all per-bank solve counts from the saved weights.

[Counts, learning curves, discovery costs and policy digests](comparison.json)
