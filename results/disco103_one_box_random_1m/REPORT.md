# Original Disco103 on randomized one-box Sokoban

Three fresh agents each trained for exactly 1,000,000 physical moves. Only the published, frozen Disco103 rule was used; no further discovery or intrinsic rewards.

| Agent | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 969/6,144 (15.77%) | 593/3,072 (19.30%) |
| Original Disco103 | 1,041/6,144 (16.94%) | 610/3,072 (19.86%) |

| Seed | Training solve rate | Held-out solve rate |
|---|---:|---:|
| 0 | 17.48% | 19.82% |
| 1 | 15.97% | 20.21% |
| 2 | 17.38% | 19.53% |

![Learning curves](learning_curves.png)

The task keeps the previous randomized two-box experiment's 256 training and 128 validation wall layouts and player starts. One box and its matched goal are retained per room, chosen with fixed random seeds. Training samples a room on each episode reset. All 384 one-box solutions were verified with the actual environment. Train and validation walls are disjoint.

Architecture and training are unchanged: released MLP512×512, action LSTM128, all prediction and auxiliary heads, two actor streams, 28-transition collections, replay batch64/capacity1024, and learning rate0.0003. Each full collection triggers one update after replay warm-up. The agent sees four stacked frames. Reward is +10 for completion and zero otherwise, with a 120-move episode limit. Oracle actions are used only to verify levels.

Final results use eight independent action-sampling banks per layout and agent seed; the curves use one bank. Saved policies and full checkpoints were reloaded and all final bank counts reproduced. Reset slots and evaluation interactions are excluded from training moves. Held-out performance describes these 128 validation rooms, not the official four-box benchmark.

Runpod GPU: NVIDIA GeForce RTX 5090. [Verification and provenance](verification.json).
