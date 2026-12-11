# Original Disco103 on randomized one-box Sokoban

Seed 0 continued from its full 8-million-move checkpoint to exactly 20 million physical training moves, adding 12 million. The agent trained with the published, frozen Disco103 rule and sparse external rewards.

| Agent | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 340/2,048 (16.60%) | 188/1,024 (18.36%) |
| Same seed at 8,000,000 moves | 488/2,048 (23.83%) | 193/1,024 (18.85%) |
| Original Disco103 at 20,000,000 moves | 497/2,048 (24.27%) | 194/1,024 (18.95%) |

| Seed | Training solve rate | Held-out solve rate |
|---|---:|---:|
| 0 | 24.27% | 18.95% |

![Learning curves](learning_curves.png)

The task keeps the previous randomized two-box experiment's 256 training and 128 validation wall layouts and player starts. One box and its matched goal are retained per room, chosen with fixed random seeds. Training samples a room on each episode reset. All 384 one-box solutions were verified with the actual environment. Train and validation walls are disjoint.

The agent uses the released MLP512×512, action LSTM128, all prediction and auxiliary heads, two actor streams, 28-transition collections, replay batch 64/capacity 1024, and learning rate 0.0003. Each full collection triggers one update after replay warm-up. The agent sees four stacked frames. Reward is +10 for completion and zero otherwise, with a 120-move episode limit. Oracle actions are used only to verify levels.

Final results use eight independent action-sampling banks per layout and agent seed; the curves use one bank. Saved policies and full checkpoints were reloaded and all final bank counts reproduced. Reset slots and evaluation interactions are excluded from training moves. Held-out performance describes these 128 validation rooms, not the official four-box benchmark.

Runpod GPU: NVIDIA GeForce RTX 4090. [Verification and provenance](verification.json).

The continuation preserves the saved agent, optimizer, replay, environment, actor, random state and counters. Earlier results remain intact; all comparisons here use only the continued seed. Parent checkpoint GPU: NVIDIA GeForce RTX 4090. This segment: NVIDIA GeForce RTX 4090. Short partial collections at earlier stopping points remain part of the interaction count and were not inserted into replay, matching the original stopping protocol. [Parent report](../disco103_one_box_random_8m/REPORT.md). [Continuation audit](continuation.json).

Final reporting was recovered from the saved 20M checkpoint after the network volume reached its storage quota. Recovery retained the final policy and its 360,736 agent updates. The durable checkpoint was reloaded on Runpod and all final evaluation bank counts reproduced. This comparison uses one agent seed.
