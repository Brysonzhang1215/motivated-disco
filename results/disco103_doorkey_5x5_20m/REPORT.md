# Original Disco103 on MiniGrid DoorKey 5×5

Seed 0 trained from scratch for exactly 20,000,000 physical actions and 391,712 agent updates on Runpod. The released Disco103 weights remained frozen; there were zero outer updates and no learned intrinsic rewards.

| Policy | Success | Mean native return | Mean episode length |
|---|---:|---:|---:|
| Uniform random | 126/1536 (8.20%) | 0.0316 | 243.5 |
| Untrained seed 0 | 118/1536 (7.68%) | 0.0317 | 243.3 |
| Disco103 at 20M | 1536/1536 (100.00%) | 0.9643 | 9.9 |

Final greedy policy: 48/48 (100.00%). The primary result is the sampled policy, evaluated with 32 action-sampling banks across all 48 possible native starting configurations (1,536 episodes). These are evaluations on the same task distribution; they are not unseen-layout generalization. One training seed is used.

![Learning curves](learning_curves.png)

MiniGrid 2.3.1, `MiniGrid-DoorKey-5x5-v0`, all seven native actions, native 250-step limit, reward `1 - 0.9 * episode_steps / 250` on success and zero otherwise. Observations are a lossless one-hot encoding of the fully observable 5×5 grid, including agent orientation. The constant mission is omitted. This differs from MiniGrid's default partial observation. There is no reward shaping, action mask, oracle training, curriculum or changed dynamics.

The original released MLP512×512/action-LSTM128 architecture, heads, optimizer and default learning rate 0.0003 are retained. Two actor streams collect 28 transitions each; uniform FIFO replay holds 1,024 trajectories and samples batches of 64. One learner update follows each collection after warm-up. Explicit reset slots and all evaluation interactions are excluded from the training budget. The final 14 moves form a partial collection that is counted but not inserted into replay.

The GPU adapter was checked against native Farama MiniGrid for all actions, legal object/door states and timeout boundaries. Native MiniGrid resets cover the same complete 48-configuration support. Saved policy and full checkpoint were reloaded and all final, initial and random evaluation banks reproduced. A native MiniGrid execution of the trained policy reproduced a complete 48-episode action bank. [Environment verification](environment_verification.json) · [Final verification](verification.json) · [Exact settings and source hashes](manifest.json).

An earlier execution of seed 0 stalled after its last logged 500,000 moves, before a full checkpoint was saved. Its logs were preserved and the same seed was restarted from scratch with GPU command buffers disabled and checkpoints after each evaluation. The 20M total describes the retained agent; discarded work from the failed executions is additional. [Restart record](restart_note.json).

A subsequent CUDA memory-access failure was recovered from the full 250,001-move checkpoint, preserving the agent, optimizer, replay, environment and RNG state. GPU memory preallocation was enabled at 50%; command buffers remained disabled. The recovered run used the same training seed and learning settings. Restarted executions are not additional independent seeds. [Runtime settings](runtime.json) · [Recovery details](restart_note.json).
