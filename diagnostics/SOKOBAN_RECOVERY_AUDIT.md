# Sokoban recovery audit

Read-only audit of existing reports, configurations and implementation. No new training or Runpod action was performed for this audit. No confirmed learning-rule, reward-alignment or terminal-observation bug was found.

## What already works

The original MLP Disco103 agent at learning rate 3e-4 learns the fixed one-box task: all three seeds reached 100% sampled and greedy success by 200k physical steps. This is stronger evidence of basic learning than the Atari firing bias. The architecture is therefore not generally incapable of learning from the Sokoban encoding.

PPO with the same MLP policy torso learns the fixed two-box task to 100% across all three seeds at about 200k steps. Its optimization and actor settings differ, so this is an environment/representational-capacity control rather than an equal-compute method comparison. It establishes that the fixed two-box observation/action mapping is usable and the MLP can represent a successful policy.

These statements are measured results in `results/diagnostics/REPORT.md`, not new experiments.

## Tested changes that did not solve the problem

At 50k steps, fixed two-box Disco with learning rates 1e-4/3e-4/5e-4 averaged 8.3%/7.8%/7.0% success. A separate two-layer Conv16/FC128 encoder at 3e-4 gave 7.6% fixed and 2.9% randomized success, versus MLP 7.8%/3.1%. Thus repeating the same short CNN comparison has no new evidential value.

Immediate reset handling reduced one-box success from 65.4% to 50.5%. Dense rewards gave 58.6% on one-box and 1.6% on random two-box. These are short diagnostic comparisons, not proof that all shaping or immediate-reset protocols must fail. Tested fresh-replay mixtures did not provide sustained improvement. No proposed recovery should silently relabel one of these already-failed variants as a new fix.

## Important update-budget gap

There are two distinct Sokoban cadences in the results:

| Saved condition | Physical budget | Actor streams | Collections per update | Updates, seed 0 | Nominal replay ratio |
|---|---:|---:|---:|---:|---:|
| Primary native diagnostic | 50k | 2 | 1 | 870 | 32 |
| Replay `original_cadence` | 50k | 2 | 1 | 870 | 32 |
| Replay uniform `extended` | 200k | 2 | 4 | 894 | 8 |

The later 200k uniform/freshness continuation is **not** a 200k test of the native two-actor, one-collection cadence. Its `collections_per_update=4` means four times fewer optimizer updates per physical step. In update count it is roughly comparable to the native 50k run.

Consequently, fixed two-box sparse training at the native cadence has not been measured at 200k or 500k in these saved diagnostic configurations. The historical 5M run used dense rewards/random layouts and cannot substitute for this control. This is a specific optimization-budget hypothesis, not permission to claim that more steps will work.

The original one-box extension demonstrated substantial improvement between 50k and 200k at native cadence. The two-box primary extension gate deliberately refused extension because its 50k curve was flat. That gate conserved compute, but it cannot establish a later native-cadence failure.

## Terminal observations are faithful to the release

The released Catch wrapper explicitly replaces a terminated state's observation with a reset state's rendering while preserving the terminal reward and LAST marker (`vendor/disco_rl/disco_rl/environments/wrappers/batched_jittable_env.py`, `_single_env_step`). The diagnostic Sokoban adapter does the same on LAST. Changing the terminal rendering to the final solved board is therefore an experimental variant, not a correction to an obvious mismatch.

The adapters differ in their next call: Sokoban uses an explicit zero-reward nonphysical LAST-to-FIRST reset, whereas the release immediately executes the next action from its already reset state. The release masks actions originating at LAST out of its loss. The existing immediate-reset ablation was worse, so there is no measured basis to switch the training protocol now.

There is still a valid sensitivity question. The meta-network consumes both time-t and time-(t+1) online/target y and z embeddings and scalar V through `td_pair`, including on terminal transitions. Its backward recurrent core resets at the terminal marker, but the current terminal transition's input already contains those next-state features. Thus final-board versus reset-board observations may affect generated targets even though Q bootstrapping is zero. A paired frozen probe could quantify this; it should not be presented as a bug or applied training fix without evidence.

## Most useful next controlled training test

Extend the existing sparse fixed-two-box **original-cadence** uniform checkpoints, preserving the original architecture, learning rate 3e-4, rewards, start states, environment, learned rule and uniform replay. Keep two actors, one collection per update, batch 64, length 28 and capacity 1024. Measure at 100k and 200k first; extend further only for actual behavioral improvement. Record successful-path target/actual log-probability changes and evaluate the original initial state separately from any diagnostic state.

Existing exact-state continuation is supported by `diagnostics/replay_staleness.py`. The source checkpoints contain learner/optimizer/meta-state, actor, environment/TS/key, replay, sampling RNG and counters. For example:

```bash
python -m diagnostics.replay_staleness \
  --task fixed_two --fresh 0 --collections 1 --steps 200000 \
  --resume-root /workspace/disco-replay-staleness/results/replay_staleness/original_cadence \
  --out results/sokoban_recovery/native200k --seeds 0 1 2
```

This command is a proposal, not an executed result in this audit. The checkpoint files are on the preserved Runpod volume; the representative local downloads do not contain all full replay checkpoints. The harness currently saves the full continuation at completion, so bounded staged continuations or periodic checkpointing should be used before a longer unattended run.

## Cheap causal probes if native cadence remains flat

The strongest unexecuted frozen probe is the previously proposed calibrated action-value injection: at the ready-to-solve fixed state, replace only the initial state's online/target Q inputs with independently measured Q(pi)(s,a), including exact Right=10, while holding pi/y/z, future inputs and saved meta-state fixed. This tests whether accurate action discrimination helps the unchanged rule produce a useful policy target. Clipping all values to [0,10] does not answer this question because it can destroy the action gap.

A separate terminal-rendering swap probe can hold rewards/terminal flags fixed and vary only LAST observations, then measure generated targets on the successful path. Neither probe establishes learning improvement or justifies changing the learned rule.

If a training curriculum is considered later, near-goal two-box initial states with unchanged terminal reward could test whether denser successful experience helps learn the latent/policy features. That changes the training start-state distribution and must be labeled as a separate experimental variant; it does not preserve the original environment-distribution control.
