# Randomized one-box Sokoban with further-discovered Disco103

Discovery started from published Disco103 and used external rewards, seed 8501, 128 fresh lifetimes, 64 meta-updates per lifetime and ten agent updates per meta-update. Each update used 32 streams and 25-transition trajectories, with 32 additional query slots per stream per meta-update.

Discovery took 73,244,701 physical moves. The rule was then frozen and a fresh seed-0 agent trained for 8,000,000 physical moves on the original 256 one-box layouts. Evaluation used eight sampling banks on these layouts and the original 128 held-out layouts.

| Method | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 340/2048 (16.60%) | 188/1024 (18.36%) |
| Published Disco103 (previous 8M run) | 488/2048 (23.83%) | 193/1024 (18.85%) |
| Further-discovered Disco103 | 323/2048 (15.77%) | 207/1024 (20.21%) |

The published control used zero task-specific discovery and was previously continued through the 1M and 3M checkpoints. The new agent trained continuously to 8M. The untrained evaluation reproduced the previous bank counts. Reloading the new saved policy reproduced every final bank count. This comparison uses one discovery seed and one agent seed.
