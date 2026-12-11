# Frozen Disco103 with learned intrinsic rewards on Asterix

The original published Disco103 architecture and weights remained frozen throughout.
Discovery trained only a reward LSTM64 and a lifetime-value LSTM64 across 1 sequential
fresh-agent lifetimes of exactly 10M physical actions each. Support, query and replay-warmup
actions all count; nonphysical reset slots do not. The last partial query closes each exact
lifetime budget. External rewards are inputs to the reward network and the outer objective;
the agent's entire reward channel is replaced by the generated scalar reward.

The final 10M reward checkpoint was selected in advance. A fresh seed-0 agent then trained
for exactly 10M actions with both the rule and reward weights frozen. Its initialization,
architecture, optimizer, learning rate, native environment, replay and evaluation settings
match the original baseline. Reward memory still evolves online across episodes.

| Policy | Original mean | Intrinsic mean | Original median | Intrinsic median |
|---|---:|---:|---:|---:|
| sampled | 1.3594 | 9.7305 | 1.0 | 10.0 |
| greedy | 1.8242 | 12.5430 | 1.0 | 12.0 |

Each row uses the same 256 reserved episode seeds. The original saved policy was evaluated
alongside the new policy. This is one final training seed, and neither episode variability nor
1 discovery lifetimes establish variability across independent complete experiment runs.
The intrinsic method uses 10M discovery plus 10M final training actions; the original uses
10M training actions. This is a comparison at equal final-agent budgets, not equal total cost.

![Development curves](comparison.png)

Discovery uses ten differentiable agent updates per outer update, two actors, 28-step
collections, replay capacity 1024 and batch 64. Four 28-step query chunks follow adaptation;
their four deferred learner updates are included in the next ten-update window. This preserves
one learner update per full collection after warm-up, apart from the last four query updates.
Replay regenerates intrinsic rewards with current parameters, a 28-transition burn-in and a
detached stored starting memory. This is truncated history, not exact reconstruction of the
entire lifetime. Gradients stop at each ten-update boundary; the lifetime critic bootstraps
external returns across episode boundaries with discount 0.9999. Its discount horizon does
not provide exact credit assignment across the full 10M actions.

The discovery checkpoint retains both intrinsic networks and their optimizer states,
completed lifetime counters, and the seed schedule. Additional complete lifetimes can
continue from that checkpoint; freezing the reward for final-agent training does not
alter or erase the discovery checkpoint. Earlier comparisons remain separate artifacts.

Final scores reproduce from the saved model, and 32 sampled trajectories match direct native
MinAtar execution. Checkpoint selection never used the reserved final scores. Native Asterix
retains all six actions, sticky probability 0.1, difficulty ramping and native termination.

[Comparison data](comparison.json) · [Verification](verification.json) · [Configuration](config.json)
