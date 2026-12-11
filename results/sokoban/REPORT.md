# Sokoban pilot

Full release Disco103 MLP agent. 1,000,119 training steps; 16.8 minutes; one seed. 256 training levels, 128 disjoint validation levels, four boxes and a 120-step limit.

| Validation metric | Untrained | Trained |
|---|---:|---:|
| Solved levels | 0.0% | 0.0% |
| Maximum boxes on targets | 0.82/4 | 0.41/4 |
| Task return | -11.52 | -11.70 |

Final greedy solve rate: 0.0%. Training-level greedy solve rate: 0.0%.

Box placement is a diagnostic, not puzzle success. This pilot is not a statistical method comparison. Full architecture/heads retained; eight actor streams reduce nominal replay reuse to eight.

A separate learning-rate check (0.003, 250k steps) also solved 0/128 levels. Budgets differ; this is not a controlled rate comparison.

![Curves](learning_curves.png)

Audit: full released rule, five heads and meta-RNN verified. Sampled actions leave the board unchanged 64.8% of the time (initial: 33.2%); greedy: 98.8%. The policy is getting stuck. See [fidelity gaps](../../research/ARCHITECTURE_AUDIT.md). An unchanged 5M-step continuation tests training duration.
