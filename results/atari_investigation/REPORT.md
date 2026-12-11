# Why the Atari seeds diverged

Measured evidence available: **20** completed frozen evaluation cases, **3** historical training runs, and **3** shared-state policy probes. Missing cases are pending, not inferred.

This investigation uses saved logs and frozen checkpoints. It takes **zero optimizer steps**, changes no learned rule or training parameter, and does not restart paid Runpod compute. The original test was actual Atari Space Invaders with four stacked RAM observations and the released MLP, not a pixel-Atari benchmark reproduction.

## What the frozen policies actually do

The native rows reproduce each training seed’s original evaluation action RNG. Fractions count actual actions only while an episode is active. FIRE includes FIRE, RIGHTFIRE and LEFTFIRE. LEFT and movement overlap FIRE for the combined actions.

| Training seed | Mean score | Firing | Moving left | Any movement | Policy entropy | Episode decisions |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 246.1 | 95.5% | 2.6% | 6.2% | 0.348 | 674.1 |
| 1 | 163.6 | 18.9% | 78.2% | 89.5% | 0.972 | 591.5 |
| 2 | 138.5 | 14.7% | 84.0% | 91.8% | 0.808 | 569.0 |

Action frequencies describe behavior but do not alone prove why a policy learned that behavior. The interventions below test specific behavioral consequences without retraining.

The final checkpoints also differ at the identical reset observation:

| Training seed | NOOP | FIRE | RIGHT | LEFT | RIGHTFIRE | LEFTFIRE |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.81% | 95.64% | 1.05% | 0.71% | 1.08% | 0.71% |
| 1 | 5.36% | 10.30% | 8.31% | 56.19% | 10.27% | 9.56% |
| 2 | 3.98% | 6.22% | 3.60% | 73.45% | 6.33% | 6.42% |

These are final trained-policy probabilities at a reset state, not the policies’ initial random weights.

## Separate training seed from evaluation randomness

Each checkpoint is evaluated on the same emulator seed bank with three crossed action-sampling RNGs. A persistent row difference cannot be explained solely by the original choice of evaluation action RNG. The across-RNG mean below covers only completed cells.

| Training seed | RNG 0 | RNG 1 | RNG 2 | Mean of completed | RNG cells |
| --- | --- | --- | --- | --- | --- |
| 0 | 246.1 | 280.0 | 233.8 | 253.3 | 3 |
| 1 | 172.3 | 163.6 | 159.5 | 165.1 | 3 |
| 2 | 131.8 | 139.1 | 138.5 | 136.5 | 3 |

## Controlled changes to executed actions

**Force fire** adds the FIRE bit while preserving the policy’s selected left/right direction: NOOP→FIRE, RIGHT→RIGHTFIRE, LEFT→LEFTFIRE. **Action histogram** samples from the native policy’s observed global action frequencies without conditioning action selection on the observation. The frozen policy parameters, observation representation, reward mapping and emulator settings remain unchanged. These are temporary behavior controls, not proposed training modifications.

| Training seed | Intervention | Mean score | Δ vs native | Paired bootstrap 95% CI | Episodes |
| --- | --- | --- | --- | --- | --- |
| 0 | force fire | 261.1 | 15.0 | [1.9, 29.7] | 64 |
| 0 | action histogram | 243.4 | -2.7 | [-42.2, 39.7] | 64 |
| 1 | force fire | 232.6 | 69.0 | [43.3, 93.5] | 64 |
| 1 | action histogram | 172.0 | 8.4 | [-21.7, 39.6] | 64 |
| 2 | force fire | 235.9 | 97.4 | [74.5, 119.8] | 64 |
| 2 | action histogram | 159.9 | 21.4 | [-1.7, 44.6] | 64 |

The intervals resample paired emulator seeds for a fixed checkpoint. They do not represent independent training-seed replications. Actions use different sampling mechanisms for the histogram control and native policy; the test shares initial emulator seeds, not identical random draws at every later step. Closed-loop state visitation can change after an action intervention. A force-fire gain identifies a consequence of insufficient firing, but does not by itself identify the training mechanism that created it. A small histogram difference is not a formal equivalence test.

## How much the action depends on the state

All policies see the same observation bank, balanced across the three native trained-policy source banks. Mean KL to the policy’s own marginal is zero for an exactly constant policy. It measures variation over these sampled correlated states, not successful spatial reasoning or behavior on all possible states.

| Training seed | Shared observations | KL to marginal | Most common greedy action | Its greedy share | Mean FIRE-only probability |
| --- | --- | --- | --- | --- | --- |
| 0 | 999 | 0.063160 | FIRE | 99.6% | 90.2% |
| 1 | 999 | 0.082853 | LEFT | 98.8% | 7.4% |
| 2 | 999 | 0.087553 | LEFT | 97.1% | 6.1% |

## Reproduction on the local CPU

The pruned inference sampler is checked against the official actor for matching logits/actions. The table separately compares complete original evaluation scores against local frozen replay, using the original emulator seeds and action RNG. CPU/GPU floating-point differences could change a sampled action, so exact score parity is measured rather than assumed.

| Training seed | Policy | CPU mean | Original GPU mean | Different episode scores | Largest score difference |
| --- | --- | --- | --- | --- | --- |
| 0 | trained | 246.09 | 246.09 | 0 | 0.00 |
| 0 | initial | 139.22 | 139.22 | 0 | 0.00 |
| 1 | trained | 163.59 | 163.59 | 0 | 0.00 |
| 1 | initial | 141.41 | 141.41 | 0 | 0.00 |
| 2 | trained | 138.52 | 138.52 | 0 | 0.00 |
| 2 | initial | 149.84 | 149.84 | 0 | 0.00 |

## What the historical optimizer logs rule out

| Training seed | Finite updates | Parameters change | First50k entropy | Last50k entropy | Last50k update KL | Largest gradient norm |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | True | True | 1.643 | 0.380 | 0.000269 | 6.07 |
| 1 | True | True | 1.763 | 1.041 | 0.000732 | 4.66 |
| 2 | True | True | 1.167 | 0.875 | 0.000308 | 5.71 |

All three learned nonuniform action preferences with measurable policy updates. This differs from the nearly uniform-policy stagnation observed in Sokoban. Finite global gradients do not establish that every loss helps the policy. Historical logs show early specialization in seed 2, but final frozen checkpoints cannot recover the exact sequence of preferences or prove why that specialization emerged. Detailed episode/return-rate analysis and reconstruction checks are in [stats.md](stats.md).

## What the unchanged meta-rule currently asks the policies to do

These are native 28-transition, batch 64 target calculations on the saved frozen-policy windows. The original pretrained rule and each checkpoint’s saved lifetime/normalization state are used; returned state is discarded. Opening windows and the first reward-containing windows are separate small probes. Firing masses below are percentages; target-minus-policy changes are percentage points.

| Seed | Window | Cohort | Transitions | π fire % | π̂ fire % | Δ fire pp | Δ LEFT-only pp | Chosen-action target log lift | Advantage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | native_batch | all_valid | 1792 | 96.999 | 96.753 | -0.246 | 0.032 | 0.017957 | -0.330 |
| 0 | native_reward_batch | all_valid | 1792 | 97.119 | 96.459 | -0.661 | 0.211 | 0.017939 | 0.820 |
| 0 | native_reward_batch | positive_reward | 1 | 97.961 | 99.080 | 1.119 | -0.276 | 0.019425 | 4.341 |
| 1 | native_batch | all_valid | 1792 | 29.014 | 28.533 | -0.480 | 0.600 | -0.046471 | -0.392 |
| 1 | native_reward_batch | all_valid | 1792 | 26.293 | 25.882 | -0.411 | 0.357 | -0.040694 | -0.430 |
| 1 | native_reward_batch | positive_reward | 1 | 16.187 | 4.784 | -11.403 | 16.344 | 0.192327 | 4.389 |
| 2 | native_batch | all_valid | 1792 | 18.804 | 19.477 | 0.673 | -0.560 | -0.040813 | -0.546 |
| 2 | native_reward_batch | all_valid | 1792 | 17.804 | 17.623 | -0.181 | 0.477 | -0.002115 | 0.761 |
| 2 | native_reward_batch | positive_reward | 4 | 13.542 | 4.633 | -8.909 | 12.200 | -0.120835 | 3.957 |

A positive external reward may pay for a shot taken several decisions earlier. The positive-reward cohort does not establish causal credit for its contemporaneous action. These small frozen windows do not reconstruct all training-time target signals or identify why an early action preference formed. A target favoring more firing is also not evidence that the combined optimizer step achieves it.

## Gradient competition under the original weighted loss

Component gradients sum back to the official combined gradient in **3/3** measured attribution probes. No optimizer step is applied. Norms already include the original component costs; cosine<0 means local opposition in raw gradient space.

| Seed | Window | Parameter group | π norm | y norm | z norm | Q norm | Aux norm | cos(total,π) | cos(other,π) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | native_reward_batch | shared_encoder | 0.20183 | 2.10859 | 0.76105 | 0.84963 | 0.03771 | -0.1577 | -0.2508 |
| 0 | native_reward_batch | policy_head | 0.11258 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 1.0000 | — |
| 0 | native_reward_batch | all_parameters | 0.23110 | 2.12410 | 0.94460 | 0.87740 | 0.05812 | -0.1060 | -0.2096 |
| 1 | native_reward_batch | shared_encoder | 0.13574 | 0.77901 | 0.20551 | 0.66621 | 0.26621 | -0.0455 | -0.1224 |
| 1 | native_reward_batch | policy_head | 0.05181 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 1.0000 | — |
| 1 | native_reward_batch | all_parameters | 0.14529 | 0.78393 | 0.31325 | 0.72207 | 0.31380 | -0.0310 | -0.1112 |
| 2 | native_reward_batch | shared_encoder | 0.07449 | 0.70557 | 0.33683 | 0.53838 | 0.09936 | 0.3239 | 0.2763 |
| 2 | native_reward_batch | policy_head | 0.04351 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 1.0000 | — |
| 2 | native_reward_batch | all_parameters | 0.08627 | 0.71636 | 0.44436 | 0.59444 | 0.15356 | 0.2823 | 0.2281 |

Large prediction-loss gradients or negative cosine can identify competition for shared features. These are raw derivatives with fixed original targets. Adam’s state and coordinate transforms, actual policy change after an update, and eventual return changes are not established by this attribution alone. Policy-head groups exclude the numbered y/head modules, as verified in the probe source.

Detailed frozen target/gradient outputs: [targets/summary.json](targets/summary.json).

## Complete-return Q calibration

Taken-action Q is compared with complete discounted Monte Carlo returns from the same frozen episodes (gamma .997). These two opening windows overlap; confidence intervals resample whole episodes rather than individual transitions. No broad Q overestimation is supported in these windows; this does not establish calibration in all states. The Sokoban +10 bound does not apply to repeated Atari rewards.

| Seed | Window origin | Taken Q | Complete MC | Q−MC | Episode-cluster 95% CI |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 93.120 | 96.685 | -3.564 | [-8.723, 1.517] |
| 0 | 11 | 96.051 | 99.934 | -3.883 | [-9.215, 1.361] |
| 1 | 0 | 55.607 | 68.749 | -13.142 | [-20.314, -6.494] |
| 1 | 11 | 57.212 | 71.059 | -13.846 | [-21.259, -6.985] |
| 2 | 0 | 51.147 | 56.241 | -5.094 | [-11.077, 0.423] |
| 2 | 11 | 52.970 | 58.131 | -5.161 | [-11.343, 0.538] |

Alignment checks and raw calibration outputs: [mc/REPORT.md](mc/REPORT.md).

## Protocol limits and next inference

The released **Catch** evaluation example uses learner batch 64, replay_ratio 32 and therefore 2 actor streams. The Atari pilot used 8 actor streams, batch 64 and one update per 28-step collection: nominal replay ratio 8, four times fewer updates per new collected transition. This is a documented harness/protocol difference; it is not a defect in the released update rule, and the Catch example is not evidence of the published Atari training defaults. The cadence is shared by all three Atari seeds, so by itself it does not explain their relative outcomes. At approximately 500k decisions, these Atari policies received about 2,230 updates. Changing that cadence would need a separate controlled experiment with a fixed environment budget and clearly reported update budget.

No learned-rule or source-code defect is established by seed divergence. Sparse/short feedback, premature action preference, representation limits, critic/latent prediction quality and loss interference remain distinct hypotheses. Do not infer that a low state-dependence statistic alone is a bug: a simple constant action can already score in this game.

Checkpoint files unchanged after frozen probes: **True**. Optimizer steps taken: **0**.

## Figures

![crossed rng scores](crossed_rng_scores.png)

![action preferences](action_preferences.png)

![frozen action interventions](frozen_action_interventions.png)

![shared state dependence](shared_state_dependence.png)

## Reproduction

Run the saved-log statistics with `python3 -m diagnostics.atari_investigate_stats`. Run the frozen probes using the preserved local CPU JAX 0.6.2 runtime and ALE-py 0.12.1, then render with `python3 -m diagnostics.atari_investigation_report --out results/atari_investigation`. The report generator only reads JSON and renders plots; it never evaluates or trains a policy. Original Atari files are preserved under `results/atari`.
