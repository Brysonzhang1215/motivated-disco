# Original Disco103 on randomized one-box Sokoban

Continued the same 2 agents (seeds 0, 1) from 1,000,000 to 3,000,000 physical moves each, adding exactly 2,000,000 moves per seed. Only the published, frozen Disco103 rule was used; no further discovery or intrinsic rewards.

| Agent | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 645/4,096 (15.75%) | 393/2,048 (19.19%) |
| Same seeds at 1,000,000 moves | 685/4,096 (16.72%) | 410/2,048 (20.02%) |
| Original Disco103 at 3,000,000 moves | 796/4,096 (19.43%) | 408/2,048 (19.92%) |

| Seed | Training solve rate | Held-out solve rate |
|---|---:|---:|
| 0 | 19.34% | 19.82% |
| 1 | 19.53% | 20.02% |

![Learning curves](learning_curves.png)

The task keeps the previous randomized two-box experiment's 256 training and 128 validation wall layouts and player starts. One box and its matched goal are retained per room, chosen with fixed random seeds. Training samples a room on each episode reset. All 384 one-box solutions were verified with the actual environment. Train and validation walls are disjoint.

Architecture and training are unchanged: released MLP512×512, action LSTM128, all prediction and auxiliary heads, two actor streams, 28-transition collections, replay batch 64/capacity 1024, and learning rate 0.0003. Each full collection triggers one update after replay warm-up. The agent sees four stacked frames. Reward is +10 for completion and zero otherwise, with a 120-move episode limit. Oracle actions are used only to verify levels.

Final results use eight independent action-sampling banks per layout and agent seed; the curves use one bank. Saved policies and full checkpoints were reloaded and all final bank counts reproduced. Reset slots and evaluation interactions are excluded from training moves. Held-out performance describes these 128 validation rooms, not the official four-box benchmark.

Runpod GPU: NVIDIA GeForce RTX 4090. [Verification and provenance](verification.json).

The continuation preserves the saved agent, optimizer, replay, environment, actor, random state and counters. The original 1-million-move results remain intact; all comparisons here use only the continued seeds. The first segment ran on an RTX 5090; the continuation ran on an RTX 4090 because the former host had no free GPU. The short partial collection at the original stopping point remains part of the interaction count and was not inserted into replay, matching the original stopping protocol. [Continuation audit](continuation.json).
