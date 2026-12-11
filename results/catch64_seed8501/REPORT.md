# Catch with 64 meta-updates per lifetime

One discovery seed (8501), 128 lifetimes, 10 agent updates per meta-update. Each discovery condition used 8,192 meta-updates and 64,684,032 physical moves. Five matched fresh-agent seeds (0–4) per condition were evaluated on 1,000 sampled games per seed per checkpoint. Every final policy was reloaded on the GPU and reproduced its catch count.

| Condition | 0 updates | 160 updates | 640 updates | Average over training¹ |
|---|---:|---:|---:|---:|
| Full intrinsic system | 12.70% | 12.64% | 12.72% | 12.67% |
| Reward learning only | 12.70% | 12.66% | 12.72% | 12.68% |
| Frozen random rule and reward | 12.70% | 12.62% | 12.76% | 12.71% |
| Published Disco103 | 12.70% | 12.76% | 12.60% | 12.72% |

¹ Trapezoidal average of sampled catch rates over 0–640 updates.

| Fresh-agent seed | Full | Reward only | Frozen | Published |
|---|---:|---:|---:|---:|
| 0 | 12.5% | 12.5% | 12.6% | 12.7% |
| 1 | 11.1% | 11.0% | 11.1% | 11.1% |
| 2 | 13.8% | 13.9% | 13.9% | 13.8% |
| 3 | 13.1% | 13.1% | 13.1% | 12.7% |
| 4 | 13.1% | 13.1% | 13.1% | 12.7% |

Only the published control used the external reward directly for agent updates. All conditions used the same 0.0003 agent learning rate, 32 environments, 25-step trajectories and 10 agent updates per round. The full and reward-only systems used the same random initial rule and reward generator. Evaluation froze the rule and generator and reset the agent. A separate reset slot followed each seven-move episode. The five fresh-agent seeds evaluate one discovered system per condition.
