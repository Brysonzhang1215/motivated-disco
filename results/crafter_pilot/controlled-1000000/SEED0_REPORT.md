# Crafter pilot, seed 0

All three fresh agents completed 1,000,000 actions and 17,826 learner updates from identical initial policy weights. Both discovered rules used 12.8M Crafter actions each. Seeds 1 and 2 are paused before training. The primary outcome is the achievement score across completed fresh-agent training episodes.

| Measure | Original Disco103 | Further-trained Disco103 | Motivated Disco | Hybrid minus further-trained |
|---|---:|---:|---:|---:|
| Training achievement score | 2.956 | 1.535 | 1.553 | +0.018 |
| Training external return per episode | 2.978 | 1.365 | 1.368 | +0.003 |
| Development achievement score, area per action | 2.256 | 1.380 | 1.303 | -0.077 |
| Development external return, area per action | 2.807 | 1.408 | 1.095 | -0.312 |
| Held-out achievement score | 3.818 | 1.505 | 1.542 | +0.037 |
| Held-out external return per episode | 3.717 | 1.459 | 1.553 | +0.094 |
| Held-out achievement score, repeat | 3.792 | 1.512 | 1.513 | +0.001 |
| Held-out external return, repeat | 3.764 | 1.498 | 1.366 | -0.133 |

External return is the native Crafter reward per completed episode. The learning-speed measures integrate the seven development checkpoints on 16 worlds and divide by 1M actions. Both held-out passes used the same 128 world and action-sampling seeds and the saved policy parameters. This pilot currently has one fresh-agent seed and one discovery seed.

## Findings from the frozen checkpoints

The learned reward ranged from -0.285 to -0.170 (mean -0.216, SD 0.019) across 3,565 physical transitions from the untrained seed-0 policy on eight diagnostic worlds. Its correlation with immediate external reward was -0.166. The hybrid’s final replay buffer contained 28,500 physical transitions, with mean learned reward -0.215, SD 0.018, and 100.0% negative rewards.

On the diagnostic trajectories, 94 positive native-reward transitions averaged -0.232 learned reward. The 3,388 zero-reward transitions averaged -0.216, and 83 negative-reward transitions averaged -0.208. Instantaneous reward correlation alone cannot establish the lifetime effect of the generator.

Replacing the learned reward with its 28-slot window mean changed the frozen hybrid rule’s target action probabilities by 0.27 percentage points of total variation on average. Replacing it with zero changed them by 8.47 points. Total variation measures probability mass redistributed across the 17 actions. This diagnostic used identical trajectories and the initial agent, and did not train an additional agent.

The further-trained rule moved 2.12% of the released parameter norm. On common native trajectories, its action targets differed from the released rule by 1.15 percentage points of total variation. Zeroing the native rewards changed targets by 6.38 points for the original and 6.36 for the further-trained rule. These probes verify that both rules respond to reward. They do not identify the cause of the observed return difference.

The reward-channel audit checked 256 native and generated replay windows against the source transitions, including 19 reset slots. The final optimizer checkpoints contained the saved policies that produced the results.

Native Crafter samples an index into a set-derived creature list when choosing an object to despawn. Two native passes using the same policy and seeds reproduced 7 of 16 episode records exactly. Sorting only those candidates by position in an isolated diagnostic reproduced 16 of 16 records. All three training runs and both reported held-out passes used unmodified native ordering.

A targeted follow-up would hold the frozen hybrid rule fixed and train matched fresh agents with either generated rewards or a constant reward set from a separate calibration sample. That would test whether transition-specific reward variation improves learning beyond the average reward offset. Such an ablation and replication across seeds remain outstanding.

## Behavior at the end of seed 0

| Measure | Original | Further-trained | Motivated |
|---|---:|---:|---:|
| Mean length of first-pass held-out episodes (actions) | 172.7 | 164.3 | 169.3 |
| Distinct achievement types unlocked on held-out worlds (of 22) | 12 | 6 | 6 |
| Final replay behavior-policy entropy (nats, maximum 2.833) | 2.277 | 2.833 | 2.833 |
| Most frequent action in final replay | do (16.9%) | make_iron_pickaxe (6.2%) | make_iron_pickaxe (6.3%) |

On the sampled replay states, Original Disco103’s average action-distribution entropy was 2.27749 nats. Further-trained Disco103 reached 2.83316 and the hybrid reached 2.83321, close to the uniform 17-action value of 2.83321. Both Crafter-trained rules therefore produced nearly uniform action selection at the end of seed 0. The same behavior in the external-reward control leaves its cause open.

## Held-out achievement unlocks

Each cell gives the percentage of the 128 first-pass episodes in which the agent unlocked that achievement at least once.

| Achievement | Original | Further-trained | Motivated |
|---|---:|---:|---:|
| collect coal | 0.00% | 0.00% | 0.00% |
| collect diamond | 0.00% | 0.00% | 0.00% |
| collect drink | 39.06% | 14.06% | 14.84% |
| collect iron | 0.00% | 0.00% | 0.00% |
| collect sapling | 94.53% | 49.22% | 53.12% |
| collect stone | 2.34% | 0.00% | 0.00% |
| collect wood | 70.31% | 25.78% | 25.78% |
| defeat skeleton | 0.00% | 0.00% | 0.00% |
| defeat zombie | 0.00% | 0.00% | 0.00% |
| eat cow | 3.91% | 0.00% | 0.00% |
| eat plant | 0.78% | 0.00% | 0.00% |
| make iron pickaxe | 0.00% | 0.00% | 0.00% |
| make iron sword | 0.00% | 0.00% | 0.00% |
| make stone pickaxe | 0.00% | 0.00% | 0.00% |
| make stone sword | 0.00% | 0.00% | 0.00% |
| make wood pickaxe | 9.38% | 0.00% | 0.00% |
| make wood sword | 11.72% | 0.00% | 0.00% |
| place furnace | 0.00% | 0.00% | 0.00% |
| place plant | 92.97% | 46.09% | 50.00% |
| place stone | 1.56% | 0.00% | 0.00% |
| place table | 43.75% | 5.47% | 6.25% |
| wake up | 92.19% | 95.31% | 95.31% |
