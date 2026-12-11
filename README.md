# Motivated Disco

I built a reinforcement learning testbed around DeepMind’s released **Disco103** update rule to ask whether a reward learned from experience helps a fresh agent learn faster or solve unfamiliar puzzles. I tested this on Sokoban and MinAtar Asterix and used MiniGrid DoorKey as an additional baseline.

[Experiment reports](results/README.md) · [Methods](docs/methods.md) · [Run on Runpod](docs/reproduce.md)

## What I built

- **Environment adapters and baselines.** I adapted the released agent to these environments, ran the frozen Disco103 baseline, and recorded learning curves against untrained, random, or other task-specific controls.
- **Lifetime-based reward discovery.** The agent learns within each lifetime using a scalar reward from an LSTM. A separate lifetime-value LSTM estimates external return across episodes. In one-box Sokoban, I froze the published update rule and trained only these two networks in the outer loop.
- **Fresh-agent transfer tests.** In two-box Sokoban, I compared released Disco103 against further discovery with external rewards and joint discovery with learned intrinsic rewards. Both discovery arms used **10 agent updates per meta-update**. I froze each resulting rule before training fresh agents and evaluated them on both training and held-out layouts.
- **Reward and replay diagnostics.** In Asterix, I added a constant reward matched to the learned reward’s mean. I also measured episode length, score per move, and reward saturation to understand what drove changes in episode score.

## What I found

| Experiment | Result | Evidence |
| --- | --- | --- |
| **Asterix** | At 10M fresh-agent actions, mean episode score was **1.36** with game reward, **9.73** with learned reward, and **11.39** with the mean-matched constant. | [Pilot results](results/intrinsic_asterix_mean_penalty_10m/summary.json) |
| **Fixed two-box Sokoban** | Released Disco103 reached **99.90%** success on its training puzzle and **1.14%** on held-out layouts. Learned intrinsic rewards reached **90.79%** and **2.60%**. The fresh-agent control reached **2.83%** on held-out layouts. | [Three-arm report](results/intrinsic_two_box_minimal_1m/REPORT.md) |
| **Randomized two-box Sokoban** | At 10M moves per seed, held-out success was **2.86%** with learned rewards, **3.22%** after further discovery with external rewards, and **2.83%** for untrained agents. | [Randomized-layout report](results/intrinsic_two_box_random25_10m/COMPARISON_REPORT.md) |
| **Randomized one-box Sokoban** | Continuing released Disco103 from 8M to 20M moves changed held-out success from **18.85%** to **18.95%**, one additional solve in 1,024 episodes. | [One-box baseline report](results/disco103_one_box_random_20m/REPORT.md) |
| **MiniGrid DoorKey** | Released Disco103 solved **1,536/1,536** sampled evaluation episodes after 20M moves in fully observable 5×5 DoorKey. These episodes came from the same task distribution used for training. | [DoorKey report](results/disco103_doorkey_5x5_20m/REPORT.md) |

![Asterix reward during discovery and episode scores for the three fresh-agent reward conditions](results/intrinsic_asterix_mean_penalty_10m/comparison.png)

*The chart uses 32 development episodes. The Asterix scores in the table use 256 reserved evaluation episodes.*

In Asterix, the constant-reward agent averaged **823 moves per episode**, versus **101** for the game-reward agent. Their scores per 1,000 moves were much closer, at **13.84** and **13.48**. The learned-reward arm scored **11.72** points per 1,000 moves. These measurements suggest longer survival explains much of the episode-score increase in this pilot. The Sokoban experiments similarly show why held-out layouts matter: solving the training puzzle reliably did not translate to solving unseen puzzles. [Asterix diagnostics](results/intrinsic_asterix_mean_penalty_20m/design_diagnosis/summary.json)

The Asterix pilot used one discovery seed and one fresh-agent seed. Learning the reward required **10M discovery actions** in addition to the **10M fresh-agent actions**. The two-box comparisons used three fresh-agent seeds per arm and one discovered rule per discovery condition. For reference, the [100M-action game-reward baseline](results/disco103_asterix_100m/REPORT.md) reached a mean score of **21.31** under the same evaluation protocol.

## Explore or reproduce

| Path | What’s inside |
| --- | --- |
| [`results/`](results/README.md) | Run reports, figures, evaluation metrics, and verification records |
| [`docs/`](docs/reproduce.md) | Experiment design and Runpod setup commands |
| [`disco_experiments/`](disco_experiments/) | Training, reward discovery, environment adapters, and evaluation |
| [`configs/`](configs/) · [`scripts/`](scripts/) | Experiment settings and run entry points |
| [`diagnostics/`](diagnostics/) | Reward, replay, and credit-assignment investigations |
| [`data/`](data/) · [`tests/`](tests/) | Sokoban splits and tests for the environments and learning code |

The [reproduction guide](docs/reproduce.md) pins the upstream DiscoRL release and lists the dependencies and commands for each environment. The reports link to the small verification artifacts included in this repository. Full checkpoints and raw traces are held with the original runs.

## References

- Google DeepMind, *Discovering state-of-the-art reinforcement learning algorithms*. [Paper](https://www.nature.com/articles/s41586-025-09761-x) · [DiscoRL release](https://github.com/google-deepmind/disco_rl)
- Zheng et al., *What Can Learned Intrinsic Rewards Capture?* [Paper](https://proceedings.mlr.press/v119/zheng20b.html)
- Google DeepMind, [Boxoban levels](https://github.com/google-deepmind/boxoban-levels)
