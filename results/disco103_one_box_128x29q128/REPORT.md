# Further discovery on randomized one-box Sokoban

The experiment used one discovery seed (8501) and one fresh-agent seed (0). Both further-discovery runs started from published Disco103 and used external rewards, 128 lifetimes, 64 meta-updates per lifetime and 10 agent updates per meta-update. Each frozen rule trained a fresh agent for 8 million physical moves. Only the scaled agent was newly trained for this comparison.

| Rule | Training layouts | Held-out layouts |
|---|---:|---:|
| Untrained | 340/2,048 (16.60%) | 188/1,024 (18.36%) |
| Published Disco103 | 488/2,048 (23.83%) | 193/1,024 (18.85%) |
| 32 players · 25 training steps · 32 query steps | 323/2,048 (15.77%) | 207/1,024 (20.21%) |
| 128 players · 29 training steps · 128 query steps | 340/2,048 (16.60%) | 194/1,024 (18.95%) |

| Discovery | Physical moves | Meta-updates | Query solves | Updates with zero query solves |
|---|---:|---:|---:|---:|
| 32 players · 25 training steps · 32 query steps | 73,244,701 | 8,192 | 11,999 | 1,980 |
| 128 players · 29 training steps · 128 query steps | 434,270,638 | 8,192 | 192,823 | 0 |

Final evaluation used eight sampled episodes per layout on 256 training and 128 held-out layouts. All three saved policies reproduced every final evaluation count on the same RTX 4090. The checkpoint curves use one sampled episode per layout. At zero training moves, the previous agent solved 44/256 training layouts and the scaled agent solved 43/256. Both used seed 0. The previous run trained on an RTX 5090 and the scaled run trained on an RTX 4090. The independent eight-episode untrained evaluation reproduced the archived baseline.

![Learning curves](curves.png)
