# Stage 1 results

Official Disco103; full MLP512×512/action-LSTM128, all heads, original optimizer and replay. Three independent policy seeds per task; 1,024 held-out episodes per evaluation.

| Task | Initial catch | Final catch | Final seed range |
|---|---:|---:|---:|
| catch_8x8 | 13.2% | 99.8% | 99.7–99.9% |
| catch_12x12 | 7.7% | 80.8% | 57.6–99.0% |

Total training/evaluation runtime: 17.5 minutes. Rule weights remain frozen; fresh policies train. Seed range is not a confidence interval. Catch 12×12 is a variant of the same task family.

![Learning curves](learning_curves.png)

Exact settings, per-seed outcomes and trained policies are saved here. This verifies learning on Catch; it does not establish performance on harder benchmarks.
