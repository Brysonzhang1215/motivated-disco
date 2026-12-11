# Learned intrinsic rewards and Disco103 on two-box Sokoban

The hybrid learned its reward and rule on the original fixed puzzle. For the comparison, both rules trained fresh policies on that puzzle. Scores count sampled episodes solved within 120 moves using the environment's +10 completion reward.

| Seed | Initial fixed | Hybrid fixed | Disco103 fixed | Initial held-out | Hybrid held-out | Disco103 held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 56/1024 | 0/1024 | 67/1024 | 30/1024 | 6/1024 | 36/1024 |
| 1 | 45/1024 | 50/1024 | 54/1024 | 29/1024 | 32/1024 | 29/1024 |
| 2 | 67/1024 | 0/1024 | 55/1024 | 28/1024 | 1/1024 | 20/1024 |
| **All** | 168/3072 (5.5%) | 50/3072 (1.6%) | 176/3072 (5.7%) | 87/3072 (2.8%) | 39/3072 (1.3%) | 85/3072 (2.8%) |

![Paired solve rates by training seed](comparison.png)

Fixed-board evaluations repeat the training puzzle. Held-out evaluation uses one episode on each of 128 distinct validation layouts per bank. The table uses eight fresh action-sampling banks per seed. All arms share initial policy seeds, sampling keys, agent optimizer, replay schedule and evaluation keys.

Discovery used 8 fresh lifetimes, 64 meta-updates, 12,188 physical actions and 18.9 seconds. The post-update query trajectories contained 2 completions. Disco103 supplied the initial rule. The intrinsic and lifetime LSTMs and outer critic started from random weights. Two consecutive differentiable agent updates let the forward rule LSTM receive a gradient. A subsequent rollout supplies separate intrinsic and external advantages.

Each transfer run used 419 agent updates and 25,200 environment slots. Reset slots consume no physical action. Both the generator and the hybrid rule were frozen during transfer. The external-reward control used the released frozen Disco103 rule.

The comparison covers one independently discovered rule and the listed fresh policy seeds. It measures early learning at this budget. Historical long-run checkpoints used more training.

### Generated rewards on fixed reference trajectories

| Transition | Count | Mean intrinsic reward | Standard deviation |
|---|---:|---:|---:|
| ordinary move | 16106 | 0.8560 | 0.0184 |
| solve | 14 | 0.6784 | 0.0053 |
| timeout | 125 | 0.8548 | 0.0073 |

The reference actor used fresh random policy weights. The generator carried its memory across episodes. These measurements describe scalar rewards produced on the sampled transitions.

[Per-seed results and measured costs](comparison.json) · [Discovery gradients and parameter changes](discovery.json) · [Independent evaluation and policy hashes](independent_evaluation.json) · [Reward measurements](reward_probe.json)
