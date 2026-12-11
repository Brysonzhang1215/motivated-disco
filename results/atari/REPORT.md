# Disco103 Atari diagnostic

This diagnostic uses **actual ALE SpaceInvaders with a stack of four RAM observations and the original MLP agent**. It tests this integration and training pipeline; it does **not** reproduce the official published pixel-based Atari benchmark. The report contains only recorded executions.

Found **3** training-seed records; **3** are marked completed. The intended protocol uses three training seeds, 500,000 agent decisions per seed, 32 development evaluation seeds and 64 independent final test seeds; the tables report the counts actually saved.

## Measured training and evaluation

| Train seed | Complete | Decisions | Emulator frames | Updates | Latest dev return | Dev n | Final test return | Test n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | True | 500055 | 1998628 | 2229 | 281.09 | 32 | 246.09 | 64 |
| 1 | True | 500141 | 1998701 | 2230 | 169.38 | 32 | 163.59 | 64 |
| 2 | True | 500017 | 1998409 | 2229 | 136.25 | 32 | 138.52 | 64 |

Learning curves show development evaluations. A held-out result is reported only when explicitly recorded separately; the latest development score is never substituted for an independent final test.

## Controls and parameter changes

| Train seed | Random return | Always-fire return | Untrained return | Dev − untrained | Parameter change |
| --- | --- | --- | --- | --- | --- |
| 0 | 145.00 | 285.00 | 164.06 | 117.03 | 38.835964 |
| 1 | 183.59 | 285.00 | 137.66 | 31.72 | 38.612553 |
| 2 | 151.88 | 285.00 | 140.00 | -3.75 | 30.630751 |

Controls use their saved evaluation returns. Always-fire can be a strong game-specific control. Parameter movement, finite gradients or a score above random alone do not establish learning.

## Independent held-out controls

All four policies use the held-out seed bank saved for that training seed. These final scores are separate from the development controls above.

| Train seed | Test n | Random | Always fire | Untrained | Trained |
| --- | --- | --- | --- | --- | --- |
| 0 | 64 | 135.78 | 285.00 | 139.22 | 246.09 |
| 1 | 64 | 172.34 | 285.00 | 141.41 | 163.59 |
| 2 | 64 | 154.69 | 285.00 | 149.84 | 138.52 |

Paired differences below are trained minus the named control on identical held-out evaluation seeds. The 95% bootstrap intervals quantify evaluation-episode uncertainty for one trained policy; they do not replace replication across training seeds.

| Train seed | Control | Paired mean difference | Paired bootstrap 95% CI |
| --- | --- | --- | --- |
| 0 | untrained | 106.88 | [72.58, 141.17] |
| 0 | random | 110.31 | [80.62, 140.08] |
| 0 | always fire | -38.91 | [-59.53, -16.09] |
| 1 | untrained | 22.19 | [-8.91, 54.45] |
| 1 | random | -8.75 | [-50.00, 30.00] |
| 1 | always fire | -121.41 | [-140.47, -100.16] |
| 2 | untrained | -11.33 | [-42.81, 20.16] |
| 2 | random | -16.17 | [-50.31, 17.73] |
| 2 | always fire | -146.48 | [-162.42, -128.67] |

## Runtime and pipeline checks

| Train seed | Recorded seconds | Parameter change norm | All metrics finite | Pretrained weights unchanged |
| --- | --- | --- | --- | --- |
| 0 | 267.9 | 38.835964 | True | True |
| 1 | 242.3 | 38.612553 | True | True |
| 2 | 235.2 | 30.630751 | True | True |

## Interpretation

Final test mean across **3** measured training seeds: **182.73**; sample SD across training seeds 56.29. Training seeds, rather than individual evaluation episodes, are the replication unit.

Final return exceeds the held-out untrained control in **2/3** measured training-seed pairs; mean difference **39.24**. This is a descriptive comparison across the measured training seeds.

Recorded development/final seed overlap: seed 0: 0, seed 1: 0, seed 2: 0.

Held-out trained/control seed banks match: seed 0: True, seed 1: True, seed 2: True.

A consistent increase over the untrained policy across independent training seeds is evidence for learning in this RAM configuration. A short flat curve identifies a diagnostic limit, not a failure of the learned rule across Atari. Q values and gradient norms are pipeline diagnostics; reward scales and behavior differ from Sokoban.

## Reproducibility

Seed 0: `seed0`; config:

```json
{
  "actor_streams": 8,
  "agent_decisions_budget": 500000,
  "discount": 0.997,
  "episode_cap_agent_decisions": 27000,
  "evaluation_episodes": 32,
  "frameskip": 4,
  "full_action_space": false,
  "game": "ALE/SpaceInvaders-v5",
  "heldout_test_episodes": 64,
  "learning_rate": 0.0003,
  "observation": "128-byte RAM normalized /255; four stacked frames, 512 floats",
  "official_commit": "9059a29f7121d60948f25ef165e08e050e9399c8",
  "replay_batch": 64,
  "replay_capacity": 1024,
  "retrace_lambda": 0.95,
  "reward": "Unclipped native external score; no shaping or intrinsic reward",
  "rollout_transitions": 28,
  "scope": "Short actual Atari RAM diagnostic; not a reproduction of a pixel-Atari benchmark",
  "seed": 0,
  "sticky_action_probability": 0.25,
  "wall_limit_seconds": 1800,
  "weights_sha256": "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa"
}
```

Seed 1: `seed1`; config:

```json
{
  "actor_streams": 8,
  "agent_decisions_budget": 500000,
  "discount": 0.997,
  "episode_cap_agent_decisions": 27000,
  "evaluation_episodes": 32,
  "frameskip": 4,
  "full_action_space": false,
  "game": "ALE/SpaceInvaders-v5",
  "heldout_test_episodes": 64,
  "learning_rate": 0.0003,
  "observation": "128-byte RAM normalized /255; four stacked frames, 512 floats",
  "official_commit": "9059a29f7121d60948f25ef165e08e050e9399c8",
  "replay_batch": 64,
  "replay_capacity": 1024,
  "retrace_lambda": 0.95,
  "reward": "Unclipped native external score; no shaping or intrinsic reward",
  "rollout_transitions": 28,
  "scope": "Short actual Atari RAM diagnostic; not a reproduction of a pixel-Atari benchmark",
  "seed": 1,
  "sticky_action_probability": 0.25,
  "wall_limit_seconds": 1800,
  "weights_sha256": "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa"
}
```

Seed 2: `seed2`; config:

```json
{
  "actor_streams": 8,
  "agent_decisions_budget": 500000,
  "discount": 0.997,
  "episode_cap_agent_decisions": 27000,
  "evaluation_episodes": 32,
  "frameskip": 4,
  "full_action_space": false,
  "game": "ALE/SpaceInvaders-v5",
  "heldout_test_episodes": 64,
  "learning_rate": 0.0003,
  "observation": "128-byte RAM normalized /255; four stacked frames, 512 floats",
  "official_commit": "9059a29f7121d60948f25ef165e08e050e9399c8",
  "replay_batch": 64,
  "replay_capacity": 1024,
  "retrace_lambda": 0.95,
  "reward": "Unclipped native external score; no shaping or intrinsic reward",
  "rollout_transitions": 28,
  "scope": "Short actual Atari RAM diagnostic; not a reproduction of a pixel-Atari benchmark",
  "seed": 2,
  "sticky_action_probability": 0.25,
  "wall_limit_seconds": 1800,
  "weights_sha256": "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa"
}
```

## Curves

![Learning curve and diagnostics](learning_and_diagnostics.png)

![Learning curve and diagnostics](heldout_controls.png)
