# Fixed two-box Sokoban research

**The saved inference policy solved 1,024/1,024 fresh trials on the repeated puzzle and 2/1,024 on held-out layouts.** Its encoder came from the successful fixed-puzzle PPO actor. Its action head received 165 Disco103 updates. Restoring the PPO encoder after those updates recovered performance on the repeated puzzle. The PPO donor was already highly competent there. The tests provide no evidence of a comparable gain from running Disco103 from scratch.

| Actor on fresh confirmation draws | Fixed puzzle | Held-out layouts |
|---|---:|---:|
| original ppo actor | 1023/1024 | 2/1024 |
| after disco | 897/1024 | 11/1024 |
| restored encoder | 1024/1024 | 2/1024 |

To play the saved inference policy, run the following command from the repository root with the experiment Python. The verified greedy solution is right, left, down, down, right, for +10.

```sh
python -m diagnostics.local_sokoban diagnostics.sokoban_play results/sokoban_research/fixed_two_actor
```

All new training used the original Disco103 update, its frozen pretrained weights, the released MLP, agent LR 0.0003, uniform replay and the sparse +10 completion reward. Each learner used two actors, 28-transition rollouts and a batch of 64. The raw runs resumed all learner, actor, environment, optimizer and replay state from the verified original 50k checkpoints. The comparison runs started separate learners. All measurements in this report ran locally on CPU after Runpod declined GPU placement.

## Behavioral results

Each number is the count of solved episodes out of 512 for a single seed, ordered 0, 1, 2. The fully trained actor handoff used seed 0. Four evaluation RNG banks were independent of training. Fixed-puzzle episodes repeat the training layout. Held-out episodes use 128 other layouts four times each. Initial and final models within each row use paired RNG. PPO pretraining added roughly 200k physical steps for the mature actor and feature transfers, and 76,403 for the partial actor. Within each transfer condition the three learner seeds share one PPO donor.

| Condition | Initial fixed solves | Final fixed solves | Final held-out solves |
|---|---|---|---|
| Raw 50k | 31, 24, 33 | 27, 24, 28 | 16, 15, 19 |
| Raw 100k | 31, 24, 33 | 31, 26, 40 | 15, 13, 16 |
| Centered walls 50k | 29, 25, 30 | 27, 26, 34 | 13, 16, 15 |
| PPO features 10k | 36, 29, 41 | 29, 24, 11 | 13, 16, 11 |
| PPO actor 10k | 511 | 451 | 5 |
| Partial PPO actor 10k | 157, 185, 146 | 97, 40, 91 | 9, 10, 15 |

![Training curves](learning_curves.png)

The raw learner preserved its original cadence through 100k. Final update counts by seed were 1771, 1771, 1771. The centered variant subtracted only the training-set wall plane before the first MLP layer. This is 75 of the 80 active entries per frame on the fixed layout. Replay stores the usual binary observations.

Across the three seeds, the raw policy solved 88/1,536 sampled episodes before training, 79/1,536 at 50k and 97/1,536 at 100k. It scored zero greedy solves in each 100k seed. Paired episode comparisons from initialization to 100k gained/lost 14/14, 10/8 and 19/12 episodes. The corresponding two-sided exact paired p-values were 1.00, 0.815 and 0.281. These checks are conditional on the fixed board and three training seeds. Centering the wall plane at 50k also gave mixed seed gains. The evidence did not justify a longer run.

For the native 50k-to-100k checkpoints, pairing the older encoder with the later head gave 33, 26 and 36 fixed solves out of 512. The complete 100k actors gave 31, 26 and 40. Restoring an earlier raw encoder did not produce the large recovery seen with the competent PPO donor.

## What the action targets encourage

Offline enumeration found 6,875 reachable physical states on the fixed board. Reverse traversal gave an exact shortest path of five actions from the start. After a box is irreversibly trapped, every continuation has zero return. At the native 50k checkpoints, 66.8–68.0% of recorded physical decisions were already in these states. On decisions with time left to solve, the target increased probability mass on moves one step closer to a shortest solution by only 0.041, 0.011 and 0.065 percentage points. The comparison includes all viable decisions, independent of eventual success.

Keeping a rewarded stream fixed and replacing its 63 neighbors with other unrewarded windows from either solvable or irrecoverable positions changed its mean setup-action target log lift by at most 0.000007 across the paired draws. Each context used distinct real streams from steps 28–56. Three draws per focal episode share data. This measures an immediate batch-context effect on four solutions. The cost of spending interaction time in deadlocks is a separate training hypothesis.

Resetting only the saved advantage normalization state softened the final push penalty in four of four probe episodes. Setup and final target lifts still had negative signs in all four. The CPU reference target probabilities differed from the archived GPU values by up to 0.0001972, so the reset comparison uses a paired CPU reference. Directly following the auxiliary Q head greedily yielded zero fixed-puzzle solves in each seed. Adding 25% uniform exploration yielded 0, 0 and 8 solves out of 256.

## Reusable policies

The one-box Disco policy again solved 128/128 one-box trials. On both fixed and held-out two-box tasks it solved 0/128. On the fixed board 84% of actions were blocked. The PPO actor handoff instead copied two compatible MLP layers and the four-action output head from a saved fixed-puzzle PPO agent. All Disco auxiliary heads used native initialization. The actor logits matched the original PPO actor on starting observations. Before any Disco training this handoff solved 128/128 fixed episodes and 1/128 held-out episodes. It greedily executed right, left, down, down, right for +10.

The subsequent full-actor experiment performed 165 real Disco updates over 10,030 two-box steps. The features-only comparison copied the two MLP layers but randomly initialized every Disco output head, including the policy. Each features-only learner took 150 updates at approximately 10k steps. It isolates the information carried by the PPO representation from that already encoded in its action readout. The source PPO actor itself learned on the same fixed puzzle.

## Which parameters carried the loss of skill

Each row swaps real parameter groups before and after 10k Disco steps on the same 512 fixed-puzzle evaluation episodes. The mature PPO actor initialized the first learner. A separately trained, partially competent PPO actor initialized the other three. The actor uses only the encoder and four-action policy head at inference. Swapping the two groups isolates their effects on behavior for these specific weights.

| Donor condition | Original actor | Updated actor | Original encoder, updated head | Updated encoder, original head |
|---|---:|---:|---:|---:|
| actor10k, seed 0 | 511 | 451 | 512 | 419 |
| partial10k, seed 0 | 157 | 97 | 125 | 69 |
| partial10k, seed 1 | 185 | 40 | 111 | 49 |
| partial10k, seed 2 | 146 | 91 | 101 | 15 |

In all four runs, retaining the original head while replacing only the encoder reduced solves. The head and encoder also interact. Restoring the original encoder in the full actor recovered 512/512 on the diagnostic draws. The exported policy was subsequently confirmed on the 1,024 fresh draws above. With the partial donor, both parts could contribute to the loss of skill.

On three naturally collected batches at the mature handoff, applying just the encoder part of one official update reduced the log probability of the five-action solution by 0.1580–0.1587. The policy-loss-only encoder update reduced it by 0.0249–0.0256. The encoder update using the other losses reduced it by 0.2409–0.2413. The initial optimizer had zero momentum. These are separate Adam updates and their effects do not add. At the trained checkpoint, a zero-current-gradient step using saved Adam history also moved the encoder. These discarded probes explain one local source of drift on this particular solution. They do not identify a universal cause of slow learning from scratch.

A discriminating next experiment would compare keeping the transferred encoder fixed during the first 10k Disco updates against updating it normally, using the partially trained actor as a common starting point and the same evaluation banks. This would directly test whether preventing encoder drift improves training behavior.

Use the project experiment Python from the repository root. The following plays the saved policy after the full-actor handoff and Disco training. Pass --sampled to sample actions. The initial handoff is retained in ppo_actor_handoff if a comparison is needed.

```sh
python -m diagnostics.local_sokoban diagnostics.sokoban_play results/sokoban_research/actor10k/fixed_two__disco__mlp__0.0003__seed0__sparse__explicit__ppo_actor
```

## Reproduction

```sh
python -m diagnostics.local_sokoban diagnostics.sokoban_adv_probe
python -m diagnostics.sokoban_solvable_credit
python -m diagnostics.local_sokoban diagnostics.sokoban_deadlock_context
python -m diagnostics.local_sokoban diagnostics.sokoban_cadence --resume-root results/recovery/sokoban_native50k_source --steps 100000 --out results/sokoban_research/native
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --encoder mlp_center_walls --steps 50000 --seeds 0 1 2 --out results/sokoban_research/centered50k
python -m diagnostics.local_sokoban diagnostics.sokoban_feature_transfer
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --ppo-features --steps 10000 --seeds 0 1 2 --out results/sokoban_research/features10k
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --ppo-actor --steps 10000 --seeds 0 --out results/sokoban_research/actor10k
python -m diagnostics.local_sokoban diagnostics.ppo --task fixed_two --steps 75000 --seeds 0 --out results/sokoban_research/ppo75k
python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --ppo-actor --donor-path results/sokoban_research/ppo75k/fixed_two__ppo__seed0/policy.pkl --steps 10000 --seeds 0 1 2 --out results/sokoban_research/partial10k
python -m diagnostics.local_sokoban diagnostics.sokoban_actor_swap CHECKPOINT_FOLDER
python -m diagnostics.local_sokoban diagnostics.sokoban_transfer_grad
python -m diagnostics.local_sokoban diagnostics.sokoban_paired_outcomes
python -m diagnostics.local_sokoban diagnostics.sokoban_restore_actor
python -m diagnostics.local_sokoban diagnostics.sokoban_research_eval CHECKPOINT_FOLDER OUTPUT_JSON
```

Full per-seed behavioral results are in evaluation/. Training folders contain policy files, metrics, source configurations and evaluation histories. The local launcher selects the same adapter as the original Runpod project. The 15 transition, credit and continuation tests passed. An additional exhaustive test checked all 27,492 outgoing actions from nonterminal states against Jumanji, including the resulting board, reward and terminal flag. DeepMind’s published Sokoban benchmark gives broader context for evaluating transfer of the learned rule. [DeepMind paper](https://www.nature.com/articles/s41586-025-09761-x)
