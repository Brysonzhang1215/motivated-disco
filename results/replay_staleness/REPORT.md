Replay-staleness diagnosis — 15 November 2026

**Fresh experience did not produce useful two-box learning. There is no validated winning configuration.** Eight fresh trajectories had a small fixed-puzzle advantage at 50k, but it almost disappeared at 200k. The tested mixtures change update diagnostics without resolving the near-uniform policy and target policy.

Executed on Runpod: 18 matched 50k runs, six original-cadence controls, and six exact-state 50k→200k continuations; three seeds per condition. Total training in this study was 2,103,026 physical steps and 13,212 updates, without double-counting continuation prefixes. The original MLP512×512/action-LSTM128, full heads, frozen Disco103 weights, update rule, optimizer and LR **3e-4** were retained. Same fixed puzzle and randomized 256/128 train/validation layouts, four semantic frames, explicit resets and completion-only +10 reward from the preceding diagnostics. No intrinsic reward, reward reshaping or successful-episode prioritization was added.

**Measured final success at 50k:** each cell averages three seeds, independently evaluated for 2,048 sampled episodes per seed after training. Fixed evaluation repeats the same puzzle; randomized evaluation uses 16 episodes on each of the same 128 held-out development layouts.

| Batch composition | Fixed two-box | Randomized two-box |
|---|---:|---:|
| Untrained | 5.86% | 2.90% |
| Existing uniform replay | 5.91% | 2.85% |
| 2 fresh + 62 replay | 6.04% | 2.95% |
| 8 fresh + 56 replay | 6.27% | 2.83% |

The 8-fresh recipe leads the fixed-task point estimate, while 2-fresh leads randomized evaluation. Neither provides substantial, consistent learning from initialization. Training/evaluation curves (run archive) use the original paired 128-episode checks at each checkpoint; their noisier final means were fixed 6.25/7.55/8.07% and randomized 2.86/2.60/3.39% for 0/2/8 fresh. Independent evaluation counts (run archive) provide the larger estimates above.

**Budget matching and genuine freshness:** eight distinct full-length trajectories require 224 collector interaction slots. All main conditions therefore collected four consecutive 2-actor, 28-transition windows under one frozen policy before one update. Every main run finished with **219 updates**, the same 50,624 interaction slots, and approximately 50,200 physical steps. Nonphysical resets are counted separately. Exact common-update 40/100/200 checks are available in success by update (run archive). This cadence has fewer updates than the historical setup; it is explicitly a matched control using the existing sampler, not a silent claim to reproduce the old cadence.

Fresh2 selects two of the eight actual windows uniformly without replacement; Fresh8 uses all eight. Mixed replay samples old entries before inserting any current window; every condition inserts all collected data into the same capacity-1024 FIFO. The uniform condition preserves original insert-then-sample behavior and can include current data by chance. Metadata never enters the learner. All forced-fresh entries had **policy-version age zero and distinct trajectory IDs**; recomputed behavior logits differed by at most 1.56e-4, with absolute KL below 9.51e-8. Freshness/age evidence (run archive) separates replay-only KL from the mechanically smaller whole-batch KL.

**Original-cadence control:** uniform versus 2-fresh was also tested on the fixed puzzle with two trajectories per collection and **870 updates each at 50k**, retaining the old update frequency. Independent success was **6.04% versus 5.96%**. Their original 128-episode evaluation rates were identical in every seed. Two-fresh reduced replay-only behavior KL from about 0.0190 to 0.0132, and changed exposure-weighted successful-terminal action Δprobability from −2.37e-4 to +1.29e-4, without improving behaviour. Original-cadence curves (run archive).

**200k exploratory continuation:** no configuration passed the initial screen of improvement in every seed plus a mean gain of at least five percentage points. However, the independent 2,048-episode check found 8-fresh better than the matched uniform control in all three fixed-task seeds, by only 0.36 percentage points on average. To test that weak consistency, both conditions were continued to 200k from full saved learner/optimizer/meta-memory/replay/environment/RNG state. This secondary decision was exploratory; the initial screen was not retrospectively marked passed. All six continuations took **894 total updates**, preserving the original 50k checkpoint files.

| Fixed two-box at 200k | Solves / 6,144 evaluation episodes | Success |
|---|---:|---:|
| Uniform replay | 366 | 5.96% |
| 8 fresh + 56 replay | 368 | 5.99% |

The final difference is **two solves**, with no useful rise in the learning curves. The larger evaluation used keys separate from training and the 128-episode curves, but reused that same key bank at 50k and 200k. It is a paired follow-up, not an independent post-selection confirmatory test, and it adds neither new training seeds nor new layouts. Continuation curves (run archive) · All independent frozen evaluations (run archive) · Exploratory selection record (run archive).

**Policy updates remained weak.** Last-interval fixed-task diagnostics at 50k, averaged over seeds:

| Guaranteed fresh | Policy / target entropy (nats) | KL before→after update | Global gradient norm |
|---|---:|---:|---:|
| 0 | 1.3847 / 1.3843 | 9.80e-6 | 0.144 |
| 2 | 1.3802 / 1.3794 | 5.52e-5 | 0.227 |
| 8 | 1.3826 / 1.3819 | 3.60e-5 | 0.223 |

Across the full fixed-task runs, exposure-weighted solving-action Δprobability was +9.29e-4, +9.62e-4 and +4.61e-4 for 0/2/8 fresh. Only about 50%, 56% and 55% of those exposures increased the solving action's probability. These are correlated replay exposures, not independent successes: the corresponding actual training solves were 70, 66 and 80 across the three seeds. For all observed actions in the within-window portion of successful episodes, mean Δprobability was −3.13e-4, −1.51e-4 and +1.24e-4 respectively. Eight-fresh improved that credit-related diagnostic, but the change did not translate into sustained solving. No monotonic behavioral improvement followed the larger fresh fraction.

At 200k, both policy and target-policy entropy were approximately **1.38627**, almost the four-action maximum ln(4)=1.38629. Before/after policy KL was below 5e-7 while global gradients remained nonzero. Parameters changed and all checked updates stayed finite. Replay-only behavior KL also fell to roughly 6–9e-6. Policy mismatch therefore became tiny while behaviour stayed stalled. Learner diagnostics (run archive) · Per-interval metrics (run archive) · per-update `updates.json` in each run folder.

**Interpretation and next experiment:** these results do not support the tested freshness mixtures as a remedy for the stalled policy. They do not rule out every form of staleness: the 8-fresh batch still contains 87.5% replay. Keep uniform replay as the clean reference; neither tested mixture merits adoption as a learning fix. A more focused next diagnostic is **Q-value calibration versus actual discounted Monte Carlo returns**, including terminal bootstraps. Some seed-2 logged scalar Q means reached 40–52 despite the completion-only task's maximum return of 10. This suggests miscalibration but does not establish an implementation bug or prove it causes the weak π targets. Audit it before changing the discovered learning rule.

Validation: **18 GPU tests passed**; all 26 upstream Python files and 42 pretrained weight tensors were verified. Shared environment, learner instrumentation and network components are unchanged from the prior diagnosis. Full checkpoints and source snapshots are preserved; representative 200k policies were downloaded and hash-checked. Tests (run archive) · Main verification (run archive) · Continuation verification (run archive) · protocol and reproduction (run archive).

Runpod `get-pod` confirmed diagnostic Pod `archived` is **EXITED** after stopping; `get-network-volume` confirmed existing 10 GB volume `archived` remains. Full training checkpoints, raw metrics, plots and source snapshots are saved under `/workspace/disco-replay-staleness/results/replay_staleness`, alongside the untouched older project/results. The GPU is released; persistent storage can continue to bill.
