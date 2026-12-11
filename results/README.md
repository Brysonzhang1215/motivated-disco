# Experiment results

## MinAtar Asterix

| Run | Evidence |
| --- | --- |
| Released Disco103 | [10M](disco103_asterix_10m/REPORT.md) · [20M](disco103_asterix_20m/REPORT.md) · [40M](disco103_asterix_40m/REPORT.md) · [100M](disco103_asterix_100m/REPORT.md) |
| Learned reward with a mean penalty | [10M pilot and constant-reward control](intrinsic_asterix_mean_penalty_10m/summary.json) · [Curves](intrinsic_asterix_mean_penalty_10m/comparison.png) · [20M discovery continuation](intrinsic_asterix_mean_penalty_20m/summary.json) |
| Reward saturation and optimizer diagnostics | [Saturation figure](intrinsic_asterix_200m/reviews/reward_collapse.png) · [Optimizer memory and episode length](intrinsic_asterix_mean_penalty_20m/design_diagnosis/summary.json) |

## Sokoban

| Run | Evidence |
| --- | --- |
| Randomized one-box, released Disco103 | [1M](disco103_one_box_random_1m/REPORT.md) · [3M](disco103_one_box_random_3m/REPORT.md) · [8M](disco103_one_box_random_8m/REPORT.md) · [20M](disco103_one_box_random_20m/REPORT.md) |
| Fixed two-box, three-arm comparison | [Report](intrinsic_two_box_minimal_1m/REPORT.md) · [Comparison data](intrinsic_two_box_minimal_1m/comparison.json) |
| Randomized two-box | [10M comparison](intrinsic_two_box_random25_10m/COMPARISON_REPORT.md) |
| Historical runs | [Two-box GPU baseline](../runpod_sokoban/results/two_box_gpu/REPORT.md) · [Four-box CPU pilot](sokoban/REPORT.md) |
| Diagnostics | [Training diagnosis](diagnostics/REPORT.md) · [Replay staleness](replay_staleness/REPORT.md) · [Whole-solution credit](sokoban_credit/REPORT.md) · [Start-state curriculum](sokoban_start_curriculum/REPORT.md) |

## Other environments

- [MiniGrid DoorKey, released Disco103](disco103_doorkey_5x5_20m/REPORT.md)
- [Catch baseline](catch64_seed8501/REPORT.md)

Reports describe the saved artifacts from the original runs. Resumable checkpoints, raw traces and worker logs are held with the original runs. Use the [reproduction guide](../docs/reproduce.md) to generate fresh artifacts.
