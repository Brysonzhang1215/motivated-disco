# Original Disco103 on MinAtar Asterix

Seed 0 trained from scratch for exactly 100,000,000 physical game actions and 1,795,923 agent updates on Runpod. The released Disco103 rule stayed frozen, with zero outer updates and no learned intrinsic rewards. Primary performance is mean episode score under the sampled policy.

This run continued the complete 40,000,000-action checkpoint for 60,000,000 additional actions. Agent/target parameters, optimizer, learner state, environment and replay RNGs, replay contents and counters were restored. The original run's 7 final partial-collection actions remain counted and unreplayed. A full collection and learner update reproduced exactly after serialization. [Continuation proof](resume_verification.json).

| Policy | At 40M | At 100M |
|---|---:|---:|
| sampled | 2.629 | 21.312 |
| greedy | 4.188 | 26.547 |


| Policy | Mean score | Median score | Mean episode length | Capped episodes |
|---|---:|---:|---:|---:|
| Uniform random | 0.664 | 0.0 | 72.6 | 0 |
| Untrained seed 0 | 0.527 | 0.0 | 69.8 | 0 |
| Disco103 sampled at 100M | 21.312 | 22.0 | 786.8 | 0 |
| Disco103 greedy at 100M | 26.547 | 25.0 | 889.1 | 0 |

Each final row uses 256 fixed episode seeds, starting at 3000000, which were not used in training or development evaluation. Scores measure the same Asterix distribution, not transfer to a new game. There is one training seed; episode variation does not establish variation across independent training runs. The evaluation-only safety cap is 10,000 actions per episode; any capped return is a partial score. Training uses native termination without a time limit.

![Learning curves](learning_curves.png)

The game uses unmodified upstream MinAtar at commit `4241f24685622cfb52f843cab9bbcf385a53484a`: all six actions, sticky-action probability 0.1, difficulty ramping enabled, native +1 treasure rewards, enemy collision termination and native 10×10×4 binary observations including direction trails. No frame stacking, reward clipping, shaping or action-repeat wrapper was added. Native environment transitions run on the Runpod host CPU; policy and learner computations run on its GPU. Ordered callbacks connect the native engine to the compiled rollout.

The released MLP512×512/action-model LSTM128, heads, optimizer and learning rate 0.0003 are unchanged. Two actor streams collect 28 transitions plus one bootstrap observation. Uniform FIFO replay holds 1,024 trajectories and samples 64; there is one agent update per collection after warm-up. Explicit LAST-to-FIRST reset slots and all evaluations are excluded from the training budget. The final 47 physical actions form a partial collection that was counted but not replayed.

Preflight checks compared the adapter with native MinAtar, checked terminal/reset alignment and absorbing evaluation, and reproduced a collector continuation including environment RNG and replay sampling. The saved policy and full checkpoint were reloaded; all final sampled, greedy, untrained and random scores reproduced exactly. A further native execution matched the first 32 sampled-policy trajectories. [Preflight proof](environment_verification.json) · [Final verification](verification.json) · [Settings and source hashes](manifest.json).
