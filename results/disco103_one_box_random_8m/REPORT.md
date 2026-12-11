# Original Disco103 on randomized one-box Sokoban

Continued the same 1 agent (seed 0) from 3,000,000 to 8,000,000 physical moves each, adding exactly 5,000,000 moves per seed. Only the published, frozen Disco103 rule was used; no further discovery or intrinsic rewards.

| Agent | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 340/2,048 (16.60%) | 188/1,024 (18.36%) |
| Same seed at 3,000,000 moves | 396/2,048 (19.34%) | 203/1,024 (19.82%) |
| Original Disco103 at 8,000,000 moves | 488/2,048 (23.83%) | 193/1,024 (18.85%) |

| Seed | Training solve rate | Held-out solve rate |
|---|---:|---:|
| 0 | 23.83% | 18.85% |

![Learning curves](learning_curves.png)

The task keeps the previous randomized two-box experiment's 256 training and 128 validation wall layouts and player starts. One box and its matched goal are retained per room, chosen with fixed random seeds. Training samples a room on each episode reset. All 384 one-box solutions were verified with the actual environment. Train and validation walls are disjoint.

Architecture and training are unchanged: released MLP512×512, action LSTM128, all prediction and auxiliary heads, two actor streams, 28-transition collections, replay batch 64/capacity 1024, and learning rate 0.0003. Each full collection triggers one update after replay warm-up. The agent sees four stacked frames. Reward is +10 for completion and zero otherwise, with a 120-move episode limit. Oracle actions are used only to verify levels.

Final results use eight independent action-sampling banks per layout and agent seed; the curves use one bank. Saved policies and full checkpoints were reloaded and all final bank counts reproduced. Reset slots and evaluation interactions are excluded from training moves. Held-out performance describes these 128 validation rooms, not the official four-box benchmark.

Runpod GPU: NVIDIA GeForce RTX 4090. [Verification and provenance](verification.json).

The continuation preserves the saved agent, optimizer, replay, environment, actor, random state and counters. Earlier results remain intact; all comparisons here use only the continued seed. Parent checkpoint GPU: NVIDIA GeForce RTX 4090. This segment: NVIDIA GeForce RTX 4090. Short partial collections at earlier stopping points remain part of the interaction count and were not inserted into replay, matching the original stopping protocol. [Parent report](../disco103_one_box_random_3m/REPORT.md). [Continuation audit](continuation.json).
