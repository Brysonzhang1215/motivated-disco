# Atari complete-return calibration

Frozen complete episodes, gamma=.997. All actions/rewards/valid flags are checked against their exact original traces. No model calls, new environment steps, optimizer updates or checkpoint mutations.

| Seed | Window origin | Taken Q | Complete MC | Q−MC | Episode-cluster 95% CI |
|---|---:|---:|---:|---:|---|
| 0 | 0 | 93.120 | 96.685 | -3.564 | [-8.723, 1.517] |
| 0 | 11 | 96.051 | 99.934 | -3.883 | [-9.215, 1.361] |
| 1 | 0 | 55.607 | 68.749 | -13.142 | [-20.314, -6.494] |
| 1 | 11 | 57.212 | 71.059 | -13.846 | [-21.259, -6.985] |
| 2 | 0 | 51.147 | 56.241 | -5.094 | [-11.077, 0.423] |
| 2 | 11 | 52.970 | 58.131 | -5.161 | [-11.343, 0.538] |

The two native28-transition windows overlap. Their confidence intervals resample64 whole frozen evaluation episodes, not1792 independent transitions, and do not establish training-seed replication. Atari has repeated native rewards; +10 is not a return bound here. Outcome-conditioned immediate-reward comparisons in JSON are descriptive and may contain few rewarded episodes.
