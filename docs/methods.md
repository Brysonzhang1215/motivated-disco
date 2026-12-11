# Methods

## Released Disco103

The frozen baselines use the published Disco103 rule at upstream revision `9059a29f7121d60948f25ef165e08e050e9399c8`. The agent keeps the released prediction heads, action model and optimizer. This repository supplies environment adapters, training loops, replay and evaluation. [Architecture audit](../research/ARCHITECTURE_AUDIT.md)

## One-box Sokoban

The released rule stays frozen during discovery. A reward LSTM replaces the scalar reward seen by the inner agent, which learns within its lifetime. The outer update credits the reward LSTM using fresh trajectories and external returns. A separate lifetime-value LSTM predicts external return across episodes. These are the two networks optimized across lifetimes.

The [pilot configuration](../configs/intrinsic_one_box.json) uses 64 lifetimes, 16 rounds per lifetime, 10 agent updates per round, 32 parallel streams, 25 transitions per agent update and 64 query slots per stream. The experiment logs physical moves separately from reset slots. Fresh agents trained with either the frozen reward generator or external rewards are compared on 128 held-out layouts.

## Two-box Sokoban

The active comparison has three arms. The released rule is the control. Further-discovered Disco103 starts from the published parameters and uses external rewards. In the intrinsic arm, the reward LSTM reads the physical transition and generates the scalar reward used by the inner agent. The lifetime-value LSTM uses external returns. The intrinsic advantage updates the Disco rule. Discovery differentiates through **10 agent updates** per meta-update.

The [fixed-puzzle comparison](../results/intrinsic_two_box_minimal_1m/REPORT.md) matches both discovery arms at 5,913,870 physical moves. Each frozen rule then trains three fresh agents for 1M moves each. Repeated trials on the training puzzle measure acquisition, and evaluation on 128 separate layouts measures transfer. The [randomized training comparison](../results/intrinsic_two_box_random25_10m/COMPARISON_REPORT.md) trains on 256 solvable layouts with disjoint wall layouts at evaluation.

## MinAtar Asterix

Native Asterix retains its six actions, 10% sticky actions, difficulty ramping and binary observations. The [baseline](../results/disco103_asterix_100m/REPORT.md) continues one seed across 10M, 20M, 40M and 100M actions. Final scores use the same 256 reserved seeds across checkpoints.

The [intrinsic pilot](../results/intrinsic_asterix_mean_penalty_10m/summary.json) freezes Disco103 and learns only the reward and lifetime-value networks. The fresh-agent comparison includes a constant matched to the learned reward's measured mean on replay. The [follow-up](../results/intrinsic_asterix_mean_penalty_20m/design_diagnosis/summary.json) records episode length and score per move. In seed 0 the constant-reward agent averaged 823 moves per episode versus 101 for the game-reward control, while their scores per 1,000 moves were 13.84 and 13.48.
