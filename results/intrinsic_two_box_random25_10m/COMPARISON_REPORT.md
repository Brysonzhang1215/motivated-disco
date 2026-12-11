# Randomized two-box Sokoban

Each method trains three fresh agents for exactly 10,000,000 physical moves each. Every training episode samples one of 256 solvable layouts. Evaluation uses those training layouts and 128 held-out layouts with disjoint wall arrangements. Success earns +10; all other rewards are zero; an episode lasts at most 120 moves.

| Method | Training layouts | Held-out layouts |
|---|---:|---:|
| Learned intrinsic reward | 102/6,144 (1.66%) | 88/3,072 (2.86%) |
| Further-discovered Disco103 | 100/6,144 (1.63%) | 99/3,072 (3.22%) |
| Untrained agent | 109/6,144 (1.77%) | 87/3,072 (2.83%) |

Final evaluation uses eight action-sampling banks per layout and agent seed. The verification pass reloaded every saved policy and training checkpoint and reproduced all bank-level solve counts. Evaluation never updates the agent.

| Method | Agent seed | Training solve rate | Held-out solve rate |
|---|---:|---:|---:|
| Learned intrinsic reward | 0 | 1.66% | 3.42% |
| Learned intrinsic reward | 1 | 1.42% | 2.54% |
| Learned intrinsic reward | 2 | 1.90% | 2.64% |
| Further-discovered Disco103 | 0 | 1.56% | 3.91% |
| Further-discovered Disco103 | 1 | 1.56% | 2.93% |
| Further-discovered Disco103 | 2 | 1.76% | 2.83% |

![Learning curves](comparison.png)

The checkpoint curves use one action-sampling bank per layout and seed. The final table uses eight independent banks, so its percentages can differ from the last plotted point.

Discovery uses 128 fresh-agent lifetimes, 16 meta-updates per lifetime, 10 agent updates per meta-update, 32 environment streams, 25-transition trajectories and 32 query slots per stream. The gradient passes through 10 agent updates. All methods share discovery seed 8501. Each method produces one learned rule; the three fresh-agent seeds do not measure variability across independent discovery runs.

The intrinsic rule and its outer critic receive generated intrinsic rewards. External rewards enter the intrinsic-reward and lifetime-value networks. Fresh-agent training freezes the learned rule and reward generator. Further-discovered Disco103 starts from the published rule and uses external rewards with its original network.

Fresh-agent training uses two actor streams, 28-transition trajectories, replay batches of 64 trajectories and replay capacity 1,024. One complete collection triggers one update after replay warm-up. Explicit reset slots and evaluation moves are excluded from the training budget.

| Method | Discovery moves | Meta-updates | Agent updates |
|---|---:|---:|---:|
| Learned intrinsic reward | 18,328,718 | 2,048 | 20,480 |
| Further-discovered Disco103 | 18,328,718 | 2,048 | 20,480 |

Runpod GPU: NVIDIA GeForce RTX 5090. [Verified counts and provenance](comparison.json)
