# Short Atari test: mixed learning

The unchanged Disco103 learner ran successfully on actual ALE Space Invaders. It showed a clear improvement in one training seed, but did not demonstrate reliable learning across the three seeds in this short budget. None beat the always-fire control.

Each policy was evaluated on 64 held-out episodes, separate from the 32-episode development bank. Scores are mean native, undiscounted external return.

| Training seed | Random | Always fire | Before training | After training | Change from before |
|---|---:|---:|---:|---:|---:|
| 0 | 135.8 | 285.0 | 139.2 | 246.1 | +106.9 |
| 1 | 172.3 | 285.0 | 141.4 | 163.6 | +22.2 |
| 2 | 154.7 | 285.0 | 149.8 | 138.5 | -11.3 |

Paired bootstrap 95% intervals for improvement over the untrained policy are [72.6,141.2], [-8.9,54.5], and [-42.8,20.2]. Only seed 0 has a clear positive improvement by this episode-level check. These intervals describe evaluation uncertainty for each trained policy; they do not replace replication across training seeds. All comparisons used the same held-out emulator seed bank for trained and control policies. Development and held-out banks are disjoint.

The development curves show different behavior across seeds. Seed 0 rises from 164 to 175 to 255 to 281 at 0/100k/250k/500k decisions. Seed 1 is 137.7/147.3/146.1/169.4. Seed 2 is 140.0/192.7/99.7/136.3, so its early gain does not persist. Final evaluations use the last checkpoint, not a selected best development point.

We executed **1,500,213 real training action decisions**, **5,995,738 emulator frames**, and **6,688 learner updates** across the three seeds. Each seed reached its 500k decision budget. Dummy LAST-to-FIRST reset calls are excluded from decision counts, and actual emulator frame deltas are recorded rather than assumed to equal four on terminal steps.

This test uses **Atari RAM**, with four 128-byte frames normalized by 255 and concatenated into 512 floats. It is the real Space Invaders game, not MinAtar. It does not test learning from pixels or reproduce the published Atari benchmark. The frame skip is 4, sticky-action probability 0.25, minimal action count 6, and episodes end on full-game termination or the 108k-frame cap. There are no no-op/FIRE/life-loss wrappers, intrinsic rewards, reward shaping or reward clipping.

The original released MLP 512x512, hypothetical action-model LSTM 128, full logits/y/z/q/auxiliary heads, optimizer and learning rule remain intact. LR is 3e-4. Agent parameters start fresh for each seed; the 42 pretrained meta-network tensors remain frozen while their normal lifetime state evolves. Uniform FIFO trajectory replay has capacity 1024, batch 64, 28-transition rollouts and 8 actor streams. Input/output dimensions follow the new environment's observation and action specs.

**Pipeline checks passed.** Six adapter tests cover nonbinary RAM handling, frame history, reward alignment, terminal rewards, explicit resets, absorbing evaluation terminals and truncation. The actual ALE smoke test confirms RAM shape 512, six expected actions and measured frame advancement. All 26 active official Python source files match commit `9059a29f7121d60948f25ef165e08e050e9399c8`. The official weight SHA256 is unchanged. Every recorded training metric is finite, every measured optimizer step changes agent parameters, and total parameter movements are 38.836/38.613/30.631 across seeds. No confirmed implementation bug was found or fixed in this test.

The evidence supports basic learning in one run, but not a strong or reproducible Atari result for this configuration. A 500k-decision budget is a diagnostic limit, so this does not establish that the meta-rule cannot learn Atari. It also does not justify attributing all Sokoban failures solely to that puzzle's spatial difficulty.

Artifacts: [full report and curves](REPORT.md), [runtime/source verification](runtime.json), adapter tests (run archive), [exact reproduction protocol](REPRODUCE.md), and per-seed result/update/episode JSON and learner checkpoints. The temporary GPU is stopped after local download verification; the final status is recorded separately in `runpod_final_status.json`.
