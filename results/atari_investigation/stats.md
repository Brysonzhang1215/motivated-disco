# Existing Atari run statistics

This analysis reads only the original JSON outputs. It takes no training or environment steps. It does not identify action preferences; those require a frozen-policy probe.

| Seed | Held-out before → after | Mean entropy first 50k | Mean entropy last 50k | Last 100 training return | Last 50k policy KL |
|---|---:|---:|---:|---:|---:|
| 0 | 139.2 → 246.1 | 1.643 | 0.380 | 248.2 | 2.686e-04 |
| 1 | 141.4 → 163.6 | 1.763 | 1.041 | 162.8 | 7.319e-04 |
| 2 | 149.8 → 138.5 | 1.167 | 0.875 | 144.5 | 3.077e-04 |

**The failed Atari runs are not experiencing the same nearly uniform-policy stagnation observed in Sokoban.** Replay policy entropy falls in all three, targets are usually slightly sharper, and actual update KL remains measurable. Low entropy alone does not explain failure: seed 0 has the lowest late entropy and the highest return.

**Seed 2 becomes selective unusually early.** At approximately 20k decisions its logged policy entropy is 0.858, versus 1.665 and 1.774 in seeds 0/1. During the first 50k, mean entropy is 1.167 versus 1.643/1.763. This is consistent with early specialization, but the logs do not say which action it favored or whether that caused the later regression.

**Both reward rate and episode length distinguish the good run.** For episodes ending after 250k decisions, mean training return is 252.4/153.5/134.9 and mean length 681.6/564.6/582.1 across seeds 0/1/2. Corresponding score per completed-episode decision is 0.370/0.272/0.232. All recorded episodes terminate naturally; none reaches the cap. Training and held-out results agree qualitatively, so the poor runs cannot be explained only by final evaluation sampling.

**No numerical optimization failure appears in the available logs.** All recorded updates are finite and change parameters. Global gradient maxima are 6.07/4.66/5.71; the largest parameter update in each seed is its first warm-up update (about 0.29), and later update norms remain nonzero. This does not exclude loss competition or incorrect gradient direction.

**Q calibration remains unresolved by these aggregate logs.** Q means and targets rise together, but their difference is not a TD error: the mean Q includes all actions and T+1 positions, whereas the target covers T transitions. Raw Q around 40–75 is not automatically overestimation here: Atari rewards accumulate, unlike the Sokoban single +10 bound.

Episode end-step reconstruction uses the synchronized 8-stream collector and one dummy call after each completed episode. Every reconstructed learner-update physical counter exactly matches the saved counter. Episode bins refer to the end of the shared environment-step call, at most 7 physical decisions after the inside-loop append event. Training episode averages condition on completion and contain changing policies; they are not frozen-policy evaluation estimates.

The 100-update-smoothed first entropy<1.2 point occurs at 189,602/360,602/23,928 decisions for seeds 0/1/2. These are descriptive stopping times, not causal thresholds or independent observations.

The most useful follow-up from these logs is to measure action preferences and state dependence on the frozen checkpoints, then compare the learned policy with constant-action and state-independent action-mixture controls. This tests whether the clear scoring gain represents spatially useful behavior or merely a favorable action bias.

Reproduce: `python3 -m diagnostics.atari_investigate_stats --source results/atari --out results/atari_investigation`.

![Existing-run diagnostics](stats_diagnostics.png)
