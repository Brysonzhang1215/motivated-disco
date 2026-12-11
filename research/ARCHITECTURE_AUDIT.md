# Authenticity audit

**The released Disco103 algorithm is intact. The Sokoban pilot is not an exact paper reproduction.**

| Component | Current pilot | Published Sokoban setting |
|---|---|---|
| Learned rule, heads, target network, meta-memory | Full official release | Retained |
| Agent encoder | Released MLP512×512 | Sokoban-specific encoder not fully specified/released |
| Environment steps | 1M | 200M |
| Observation | Four symbolic channels, one frame | Four stacked frames |
| Training data | Uniform replay only | 90% replay + 10% fresh |
| Replay capacity | 1,024 trajectories (~28K transitions) | 880,000 (table does not specify the unit) |
| Learning rate | Constant 0.0003 | Cosine 0.0003 → 0 |
| Weight decay | None | 0.1 |

Source: [paper, Methods and Extended Data Table 6](https://www.nature.com/articles/s41586-025-09761-x), [released network](https://github.com/google-deepmind/disco_rl/blob/main/disco_rl/networks/nets.py).

**Next:** continue the identical checkpoint to 5M steps, capped at two additional CPU hours. This isolates training duration. Preserve the 1M result. Zero solves at 1M does not establish algorithm failure; longer training may also fail.

Before a final architecture comparison: freeze a working baseline, document remaining paper differences, use at least three paired seeds, and match interaction and learner budgets.

Prepared calibration: four frames, 8 fresh + 72 replay trajectories, cosine learning rate and weight decay 0.1. Lossless packed replay stores ~880K transitions in roughly 200 MiB; three learner updates match full replay numerically. The full released MLP and all heads remain. This is a protocol calibration, not an exact paper reproduction. Official test levels are reserved and unscored.
