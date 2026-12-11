# Whole-solution credit investigation

**The hypothesis that weak final-push credit is compensated by strong earlier setup credit is not supported in the trained checkpoints tested.** Some earlier actions receive positive target lift, but average productive setup credit and complete-path target lift remain negative. Actual parameter updates are more mixed because the original optimizer combines several losses and momentum.

The analysis reuses **6,144 complete first episodes** at 12 frozen checkpoint cases, including **391 successful solutions**. Nine trained cases contain **294 successes**; the other three cases are seeded initial policies. These are three training seeds, not twelve independent training replications.

## Productive setup moves versus the final push

Rows below use the native two-actor, one-collection-per-update checkpoints at 50k steps. Setup means are calculated per successful episode after erasing repeated physical-state loops, then averaged across episodes. Loop erasure labels a subset of the actual recorded actions; it does not assert that these form an optimal solution or that changing history would leave policy outputs unchanged. Positive log lift strengthens the recorded action target; negative lift weakens it.

| Seed | Successes | Setup mean lift | Final push lift | Whole-path sum lift | Positive loop-erased path sums |
| --- | --- | --- | --- | --- | --- |
| 0 | 34 | -0.000890 | -0.005482 | -0.116679 | 14.7% |
| 1 | 31 | -0.002983 | -0.005316 | -0.136615 | 0.0% |
| 2 | 36 | -0.042572 | -0.080986 | -1.309348 | 0.0% |

All nine trained checkpoint cases have negative mean setup lift and negative mean loop-erased path-sum lift. The three 200k checkpoint cases used the previously reported four-collections-per-update cadence; they are not native-cadence 200k results. The individual sequence, role and probability records are saved in each case directory.

## Example: a complete five-action success

This is a naturally sampled successful episode from seed 1, not a forced training demonstration. The batch containing it is unchanged and has two successful first episodes among its 64 streams.

| Move | Role | Target log lift | Actual full-update log change |
| --- | --- | --- | --- |
| 1 | Right: place first box | -0.004137 | 0.000328 |
| 2 | Down: setup | -0.002123 | -0.000108 |
| 3 | Left: setup | -0.003205 | 0.000281 |
| 4 | Down: setup | -0.003477 | -0.000098 |
| 5 | Right: solve | -0.005875 | 0.000302 |

In this episode all five generated taken-action target lifts are negative, despite correct terminal reward +10. The full update still increases some action probabilities. Target lift and actual update direction therefore must be measured separately.

## Disposable update tests

One official update was applied to a discarded copy of each original-cadence learner using its saved native 28×64 actor batch. Rewards, actions, behavior logits, optimizer state and learned rule were preserved. No updated policy or meta-state was persisted. All reconstructed valid pre-terminal observations exactly match the saved frames. Actor/learner compilation differences in stored logits are checked within measured float32 precision.

| Seed | Rewarded batch transitions | Successful first episodes | Whole actual-path Δlogp | Retained-step sum Δlogp | Exact five-action solution probability relative change |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1 | 0.000595 | -0.001041 | -0.1557% |
| 1 | 2 | 2 | 0.001129 | 0.001003 | 0.0684% |
| 2 | 1 | 1 | 0.000202 | -0.002089 | -0.2578% |

All four sampled successful episodes have a positive whole-recorded-path log-probability change after their batch update. For seeds 0 and 2, however, the retained productive-step sum decreases: favorable changes to extra walks/blocked actions can hide weaker credit to the useful path. The diagnostic exact five-action solution becomes less likely in seeds 0 and 2 and slightly more likely in seed 1. That solution is only evaluated; it is never inserted as training data. These three conditional one-step probes do not demonstrate changes in overall evaluation success.

## Outcome matching and limitations

Decisions were also grouped by identical four-frame observation, elapsed episode time and action. Within the native 50k cases, success-conditioned target lift minus failure-conditioned lift averages -0.002353/-0.002017/-0.005414 across seeds 0/1/2. This provides no consistent hidden positive setup-credit signal. These descriptions condition on eventual success; future and batch context differ, so they do not establish causal action values.

Path target log sums are not probabilities under a single deployable target policy: π̂ can depend on future observations, rewards and batch context. Mean path sums also favor shorter paths, which is why per-step means, loop-erased subsets and a fixed five-action sequence are reported separately. Bootstrap outputs resample whole episodes and, additionally, the eight native batch groups to acknowledge shared target-generation context. Neither replaces replication across training seeds. Only final frozen checkpoints are tested; exact historical target evolution cannot be recovered from scalar logs.

No confirmed learned-rule defect is established. The result isolates weak useful path credit at these checkpoints; value/prediction inputs, normalization/lifetime state, competing losses and optimizer history remain possible causes. The single recommended next experiment is a frozen-batch probe that changes only the advantage-normalization state (adv_ema_state), comparing saved and freshly initialized states on these identical successful paths. Keep learned parameters, target-network parameters, TD-normalization state and lifetime RNN state fixed, and discard returned state. This has not been run and would diagnose sensitivity, not establish a training fix.

## Reproduction and preservation

Run these commands from the repository root in the existing experiment environment (Python 3.12.3, JAX 0.6.2). The trace and report need NumPy and matplotlib; the disposable update probe also needs the original DiscoRL dependencies and saved learner files.

```sh
python -m diagnostics.sokoban_credit_trace
JAX_PLATFORMS=cpu python -m diagnostics.sokoban_credit_update
python -m pytest -q diagnostics/test_sokoban_credit.py
python -m diagnostics.sokoban_credit_report
```

This investigation ran locally on CPU, with three discarded optimizer steps and zero persisted training updates. The original policies and pretrained weights retain their recorded hashes. See verification.json for counts, provenance and source hashes.

Artifacts: [all case statistics](summary.json), [discarded-update results](updates/summary.json), [trace source](../../diagnostics/sokoban_credit_trace.py), [update-probe source](../../diagnostics/sokoban_credit_update.py).

![Setup and final credit](setup_and_final_credit.png)

![Credit along the path and actual update](path_credit_and_update.png)
