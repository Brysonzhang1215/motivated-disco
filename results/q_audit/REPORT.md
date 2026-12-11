# Disco103 Q-value audit

Executed evidence: **18/18** frozen-policy checkpoint cases, **12/12** fixed-puzzle action-branch cases, and **36** saved-batch counterfactual probes. Missing cases are not inferred.

These probes take **zero optimizer steps**. They retain the original agent, pretrained learned update, learning rate 3e-4, uniform-replay checkpoints, sparse completion reward and environment. They cannot establish that any proposed training change improves learning.

Mean taken-action Q exceeds complete Monte Carlo return in **12/18** measured cases; case-level mean bias ranges from **-0.143 to 38.955** raw return units. Mean taken-action Q itself exceeds the +10 return bound in **1/18** cases.

Q is decoded with the official categorical expectation followed by the inverse signed-hyperbolic transform exactly once. The categorical support ±300 is in transformed units. Each episode has only one terminal +10 reward, so raw Q above 10 violates the external-return bound; an individual realized Q−MC error also contains Monte Carlo noise.

## Complete-episode calibration

Rows average selected-action values over valid physical transitions in the first complete episode of each stream, using γ=.997. The Q/MC/bias columns weight transitions; per-episode errors are retained in each case’s `episodes.csv`. Random validation boards are sampled with balanced reset IDs. Training seeds remain the experimental replication unit.

| Checkpoint | Seed | Solves | Success | Q taken | MC | Q−MC | Q>10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed initial | 0 | 32/512 | 6.2% | 1.099 | 0.133 | 0.965 | 0.0% |
| Fixed initial | 1 | 29/512 | 5.7% | 0.045 | 0.151 | -0.106 | 0.0% |
| Fixed initial | 2 | 36/512 | 7.0% | 0.687 | 0.191 | 0.496 | 0.0% |
| Fixed 50k matched | 0 | 30/512 | 5.9% | 1.447 | 0.144 | 1.303 | 0.0% |
| Fixed 50k matched | 1 | 32/512 | 6.2% | 0.037 | 0.180 | -0.143 | 0.0% |
| Fixed 50k matched | 2 | 30/512 | 5.9% | 39.109 | 0.154 | 38.955 | 100.0% |
| Fixed 50k original cadence | 0 | 34/512 | 6.6% | 0.066 | 0.185 | -0.119 | 0.0% |
| Fixed 50k original cadence | 1 | 31/512 | 6.1% | 0.053 | 0.180 | -0.128 | 0.0% |
| Fixed 50k original cadence | 2 | 36/512 | 7.0% | 1.667 | 0.201 | 1.466 | 0.0% |
| Fixed 200k | 0 | 34/512 | 6.6% | 0.187 | 0.176 | 0.011 | 0.0% |
| Fixed 200k | 1 | 31/512 | 6.1% | 0.071 | 0.184 | -0.113 | 0.0% |
| Fixed 200k | 2 | 36/512 | 7.0% | 0.369 | 0.208 | 0.161 | 0.0% |
| Random initial | 0 | 13/512 | 2.5% | 1.032 | 0.120 | 0.912 | 0.0% |
| Random initial | 1 | 17/512 | 3.3% | 0.127 | 0.149 | -0.023 | 0.0% |
| Random initial | 2 | 17/512 | 3.3% | 0.766 | 0.118 | 0.648 | 0.0% |
| Random 50k matched | 0 | 13/512 | 2.5% | 2.436 | 0.127 | 2.309 | 0.0% |
| Random 50k matched | 1 | 15/512 | 2.9% | 0.598 | 0.127 | 0.471 | 0.0% |
| Random 50k matched | 2 | 19/512 | 3.7% | 5.841 | 0.146 | 5.695 | 0.0% |

### Successful and unsuccessful episode transitions

These conditional groups select episodes by their realized outcome. A higher successful-episode MC return is guaranteed by this selection; their Q/error differences alone do not establish action-value calibration or causal ranking. Use the unconditional results above and the same-state action branches below for those questions.

| Checkpoint | Seed | Success Q | Success MC | Success Q−MC | Failure Q | Failure MC | Failure Q−MC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed initial | 0 | 1.013 | 9.530 | -8.518 | 1.100 | 0.000 | 1.100 |
| Fixed initial | 1 | 0.118 | 9.272 | -9.154 | 0.044 | 0.000 | 0.044 |
| Fixed initial | 2 | 0.701 | 9.282 | -8.581 | 0.687 | 0.000 | 0.687 |
| Fixed 50k matched | 0 | 1.450 | 9.412 | -7.962 | 1.447 | 0.000 | 1.447 |
| Fixed 50k matched | 1 | 0.037 | 9.200 | -9.162 | 0.037 | 0.000 | 0.037 |
| Fixed 50k matched | 2 | 39.090 | 9.269 | 29.821 | 39.109 | 0.000 | 39.109 |
| Fixed 50k original cadence | 0 | 0.072 | 9.265 | -9.193 | 0.066 | 0.000 | 0.066 |
| Fixed 50k original cadence | 1 | 0.085 | 9.162 | -9.077 | 0.052 | 0.000 | 0.052 |
| Fixed 50k original cadence | 2 | 2.088 | 9.328 | -7.241 | 1.658 | 0.000 | 1.658 |
| Fixed 200k | 0 | 0.617 | 9.276 | -8.658 | 0.178 | 0.000 | 0.178 |
| Fixed 200k | 1 | 0.093 | 9.144 | -9.051 | 0.071 | 0.000 | 0.071 |
| Fixed 200k | 2 | 0.668 | 9.280 | -8.612 | 0.362 | 0.000 | 0.362 |
| Random initial | 0 | 0.688 | 8.947 | -8.259 | 1.037 | 0.000 | 1.037 |
| Random initial | 1 | 0.140 | 9.018 | -8.878 | 0.126 | 0.000 | 0.126 |
| Random initial | 2 | 0.668 | 9.104 | -8.435 | 0.768 | 0.000 | 0.768 |
| Random 50k matched | 0 | 2.435 | 8.901 | -6.465 | 2.436 | 0.000 | 2.436 |
| Random 50k matched | 1 | 0.597 | 9.034 | -8.437 | 0.598 | 0.000 | 0.598 |
| Random 50k matched | 2 | 5.841 | 9.041 | -3.200 | 5.841 | 0.000 | 5.841 |

## Native advantages and policy targets

“Solve adv/lift” refer to the terminal action that completed a sampled puzzle. Lift is log π̂(action)−log π(action); positive values strengthen its target probability. These groups condition on realized success and are descriptive, so comparing them with failed trajectories alone does not prove incorrect action ranking. Entropy and KL use all valid first-episode transitions; KL direction is target π̂ to current π.

| Checkpoint | Seed | Solve adv | Solve lift | H(π) | H(π̂) | KL(π̂∥π) |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed initial | 0 | 8.997 | 0.151 | 1.383938 | 1.348212 | 2.556e-02 |
| Fixed initial | 1 | 9.849 | 0.001 | 1.384926 | 1.353281 | 2.819e-02 |
| Fixed initial | 2 | 9.367 | -0.180 | 1.386241 | 1.356841 | 2.969e-02 |
| Fixed 50k matched | 0 | 8.486 | -0.037 | 1.386050 | 1.386023 | 1.793e-04 |
| Fixed 50k matched | 1 | 9.961 | -0.004 | 1.386271 | 1.386284 | 6.636e-06 |
| Fixed 50k matched | 2 | -30.743 | 0.071 | 1.383223 | 1.383389 | 6.030e-04 |
| Fixed 50k original cadence | 0 | 9.936 | -0.005 | 1.386281 | 1.386288 | 4.868e-06 |
| Fixed 50k original cadence | 1 | 9.899 | -0.005 | 1.386286 | 1.386290 | 3.051e-06 |
| Fixed 50k original cadence | 2 | 7.736 | -0.081 | 1.386165 | 1.386132 | 1.582e-04 |
| Fixed 200k | 0 | 8.976 | 0.000 | 1.386259 | 1.386267 | 1.097e-05 |
| Fixed 200k | 1 | 9.898 | -0.005 | 1.386289 | 1.386291 | 2.810e-06 |
| Fixed 200k | 2 | 9.242 | -0.023 | 1.386250 | 1.386225 | 3.072e-05 |
| Random initial | 0 | 9.393 | -0.057 | 1.384542 | 1.340103 | 3.566e-02 |
| Random initial | 1 | 9.841 | -0.080 | 1.385503 | 1.347301 | 3.641e-02 |
| Random initial | 2 | 9.301 | -0.118 | 1.386003 | 1.343564 | 4.152e-02 |
| Random 50k matched | 0 | 7.448 | -0.041 | 1.386187 | 1.386057 | 2.450e-04 |
| Random 50k matched | 1 | 9.374 | -0.009 | 1.385187 | 1.385257 | 9.315e-05 |
| Random 50k matched | 2 | 3.890 | -0.093 | 1.385807 | 1.386093 | 2.610e-04 |

Maximum observed absolute terminal Retrace-target minus terminal reward: **0.000000**. This checks terminal bootstrapping in the sampled data; source parity and numerical tests are separate evidence. A nonterminal bootstrapped target above 10 can arise from miscalibrated successor values even when Retrace and terminal masking are implemented correctly.

## Same-state action-conditioned values

Each native observation is held fixed while the first action is assigned uniformly across four balanced arms. Continuation actions come from the frozen policy. This estimates Qπ(s,a) without selecting states by eventual success. For the ready-to-solve state, Right terminates immediately and its exact return is +10. The table reports this arm; its original native 28×64 policy-target computation retains the uniform behavior probability at that first action.

| Checkpoint | Seed | Q(right) | Exact MC | π(right) | π̂(right) | Adv | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed initial | 0 | 1.039 | 10.000 | 0.277 | 0.293 | 9.142 | 0.059 |
| Fixed initial | 1 | 0.243 | 10.000 | 0.267 | 0.263 | 9.767 | -0.017 |
| Fixed initial | 2 | 0.439 | 10.000 | 0.247 | 0.230 | 9.438 | -0.072 |
| Fixed 50k matched | 0 | 1.447 | 10.000 | 0.256 | 0.246 | 8.488 | -0.040 |
| Fixed 50k matched | 1 | 0.037 | 10.000 | 0.251 | 0.250 | 9.961 | -0.005 |
| Fixed 50k matched | 2 | 39.088 | 10.000 | 0.271 | 0.274 | -30.738 | 0.011 |
| Fixed 50k original cadence | 0 | 0.075 | 10.000 | 0.248 | 0.247 | 9.936 | -0.004 |
| Fixed 50k original cadence | 1 | 0.110 | 10.000 | 0.250 | 0.249 | 9.896 | -0.006 |
| Fixed 50k original cadence | 2 | 2.220 | 10.000 | 0.251 | 0.230 | 7.628 | -0.085 |
| Fixed 200k | 0 | 1.177 | 10.000 | 0.254 | 0.252 | 9.026 | -0.007 |
| Fixed 200k | 1 | 0.111 | 10.000 | 0.251 | 0.249 | 9.893 | -0.006 |
| Fixed 200k | 2 | 0.769 | 10.000 | 0.247 | 0.242 | 9.203 | -0.021 |

## Matched-input Q sensitivity

Only online and target Q logits are changed for an identical saved trajectory, checkpoint meta-state and pretrained update rule. Clip constrains decoded Q to [0,10], Zero sets Q to zero, and +40 adds a common raw-value offset. These are diagnostic interventions on target generation; they are not applied to training. The round-trip control decodes and reencodes Q without changing its intended raw value. Prefer a saved successful batch when available; rows with no solving action cannot measure solving-action sensitivity.

| Checkpoint | Seed | Solve n | Clip Δadv | Clip Δlift | Zero Δlift | +40 Δlift | Roundtrip max Δπ̂ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed initial | 0 | 1 | 0.000 | 0.000 | -0.197 | -0.153 | 0.000050 |
| Fixed initial | 1 | 1 | 0.000 | -0.003 | 0.005 | 0.060 | 0.000088 |
| Fixed initial | 2 | 1 | 0.000 | 0.000 | 0.194 | 0.250 | 0.000044 |
| Fixed 50k matched | 0 | 2 | 0.000 | -0.000 | 0.034 | 0.010 | 0.000078 |
| Fixed 50k matched | 1 | 2 | 0.000 | 0.000 | 0.001 | -0.042 | 0.000058 |
| Fixed 50k matched | 2 | 1 | 30.735 | 0.028 | 0.008 | -0.013 | 0.000063 |
| Fixed 50k original cadence | 0 | 1 | 0.000 | -0.000 | 0.005 | -0.051 | 0.000054 |
| Fixed 50k original cadence | 1 | 2 | 0.000 | 0.000 | 0.003 | -0.041 | 0.000108 |
| Fixed 50k original cadence | 2 | 1 | 0.000 | 0.000 | 0.092 | 0.044 | 0.000051 |
| Fixed 200k | 0 | 3 | 0.000 | 0.000 | -0.011 | -0.021 | 0.000123 |
| Fixed 200k | 1 | 2 | 0.000 | 0.000 | 0.003 | -0.040 | 0.000112 |
| Fixed 200k | 2 | 1 | 0.000 | 0.000 | 0.007 | -0.022 | 0.000060 |
| Random initial | 0 | 1 | 0.000 | 0.001 | -0.166 | -0.107 | 0.000082 |
| Random initial | 1 | 1 | 0.000 | -0.009 | 0.129 | 0.164 | 0.000088 |
| Random initial | 2 | 1 | 0.000 | -0.000 | 0.163 | 0.214 | 0.000081 |
| Random 50k matched | 0 | 1 | 0.000 | 0.000 | 0.059 | -0.011 | 0.000054 |
| Random 50k matched | 1 | 1 | 0.000 | -0.000 | -0.000 | -0.031 | 0.000083 |
| Random 50k matched | 2 | 1 | 0.000 | 0.000 | 0.105 | 0.041 | 0.000045 |

A paired lift change demonstrates that Q inputs affect this fixed target computation. It does not demonstrate improved exploration, better parameter updates, or a successful end-to-end learning fix. Terminal exact-return checks, state-matched values and these controlled input interventions must be interpreted together.

## Figures

![q vs mc](q_vs_mc.png)

![solving action targets](solving_action_targets.png)

![ready to solve](ready_to_solve.png)

## Validation and limits

Source audit: [Q_MATH_AUDIT.md](../../diagnostics/Q_MATH_AUDIT.md). Numerical test source: [test_q_math.py](../../diagnostics/test_q_math.py). Those links describe the audit; test execution is claimed only when recorded below.

Recorded runtime/test metadata:

```json
{
  "all_checkpoint_files_unchanged": true,
  "architecture": "Released Disco103 agent MLP/action-LSTM and output heads",
  "checked_files": [
    "disco_rl/__init__.py",
    "disco_rl/agent.py",
    "disco_rl/environments/__init__.py",
    "disco_rl/environments/base.py",
    "disco_rl/environments/catch.py",
    "disco_rl/environments/jittable_envs.py",
    "disco_rl/environments/wrappers/__init__.py",
    "disco_rl/environments/wrappers/batched_env.py",
    "disco_rl/environments/wrappers/batched_jittable_env.py",
    "disco_rl/environments/wrappers/single_stream_env.py",
    "disco_rl/networks/__init__.py",
    "disco_rl/networks/action_models.py",
    "disco_rl/networks/meta_nets.py",
    "disco_rl/networks/nets.py",
    "disco_rl/optimizers.py",
    "disco_rl/types.py",
    "disco_rl/update_rules/__init__.py",
    "disco_rl/update_rules/actor_critic.py",
    "disco_rl/update_rules/base.py",
    "disco_rl/update_rules/disco.py",
    "disco_rl/update_rules/input_transforms.py",
    "disco_rl/update_rules/policy_gradient.py",
    "disco_rl/utils.py",
    "disco_rl/value_fns/__init__.py",
    "disco_rl/value_fns/value_fn.py",
    "disco_rl/value_fns/value_utils.py"
  ],
  "checkpoint_sha256": {
    "fixed_matched50k__seed0": "deddad79fba6213344f355fc4beaf8083f43af7c5880b40e818533720921d3a0",
    "fixed_matched50k__seed1": "8f39b84d6b66965ef3ba896b6bb05bd51613a7cdb33a23d9733a11ddf9d124df",
    "fixed_matched50k__seed2": "09ffd2fbcb192d81b1a87dad4a68d72fad96fdf617ed9bb18b584e0016906273",
    "fixed_original50k__seed0": "1b693e7575a8fc2a30821c4b01467fa72a10ed3df869cda8c1e2e14feed619b2",
    "fixed_original50k__seed1": "a411a784140e03df5d36b3bdf08319e9a2122484c9d84007ee4bcb844f26542d",
    "fixed_original50k__seed2": "15b83327e8de353232a1738b1211ecede1aa7d41102116439d293c01379334af",
    "fixed_uniform200k__seed0": "700fd7e36906d435a69987b21aed5542944d67063f0e067e7c90407f23c68f4c",
    "fixed_uniform200k__seed1": "e9ca057c580003fc49d1d7e30992a7e0083bcb72803ca2afd4c132a127f10c08",
    "fixed_uniform200k__seed2": "fb3baba5bb48c3b69fc1441153e996dac66ffc8083b2f3bf2e6eff61743cf138",
    "random_matched50k__seed0": "219b3f89f6f621980622339d8829105e39da42e14d4788a226035faff3f325df",
    "random_matched50k__seed1": "1ea8bbd41c1a16a3136528e93906fe0cc70c93f579f4df5d5a31875304bb7791",
    "random_matched50k__seed2": "3635350185dc7d715ff52051f51ecc8f85892977a7885d3a25b0ab8f841954f7"
  },
  "devices": [
    "cuda:0"
  ],
  "diagnostic_source_sha256": {
    "diagnostics/q_audit_report.py": "f3622d4372932fd498b8764f04125b74d72a8dcff424bcba3fb3e1f564145845",
    "diagnostics/q_branches.py": "129d6e862d000c032bebb72028f7045c883f26efb7c6620c42b69c66f9c68e9b",
    "diagnostics/q_counterfactual.py": "5cb97252486e7d531cc6fde5d69c80f820180fe1891d2471b639c1d9bba7d1d4",
    "diagnostics/q_history.py": "9b17efd7cdb83fd9c07c16b8433c8aaad6f361c155364681e92afc6022ce9818",
    "diagnostics/q_provenance.py": "0c5aec5f812eb0f773b9c9565455aa6ffa27c30dafdceb1d57fe5246b330ac37",
    "diagnostics/q_trajectories.py": "e4544adabdf51eeedf5ffff824e1751bd656a98829e94fd6d0ef2915931c129d"
  },
  "discount": 0.997,
  "installed_source": "/workspace/disco-diagnostics/venv/lib/python3.12/site-packages/disco_rl",
  "jax": "0.6.2",
  "learning_rate": 0.0003,
  "network_volume_id": "archived",
  "numerical_and_transition_tests": "20 passed; 3 dependency deprecation warnings",
  "official_commit": "9059a29f7121d60948f25ef165e08e050e9399c8",
  "official_python_files_identical": 26,
  "optimizer_steps_taken": 0,
  "pod_id": "archived",
  "pretrained_weights_sha256": "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa",
  "python": "3.12.3",
  "replay": "Existing uniform-replay checkpoints; no new learner updates or replay changes",
  "retrace_lambda": 0.95,
  "rewards": "Sparse +10 completion only; all other physical/reset transitions zero",
  "rlax": "0.1.7",
  "weights_unchanged": true
}
```

No implementation bug or effective training remedy is inferred solely from miscalibrated values. The checkpoint comparisons use frozen policies; they do not rerun training, vary parameters, or validate a new learning rule. Any next training experiment must target a specific mechanism supported by these measured probes.
