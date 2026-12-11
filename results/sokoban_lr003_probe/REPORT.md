# Sokoban pilot

Full release Disco103 MLP agent. 250,143 training steps; 5.4 minutes; one seed. 256 training levels, 128 disjoint validation levels, four boxes and a 120-step limit.

| Validation metric | Untrained | Trained |
|---|---:|---:|
| Solved levels | 0.0% | 0.0% |
| Maximum boxes on targets | 0.82/4 | 0.62/4 |
| Task return | -11.52 | -11.63 |

Final greedy solve rate: 0.0%. Training-level greedy solve rate: 0.0%.

Box placement is a diagnostic, not puzzle success. This pilot is not a statistical method comparison. Full architecture/heads retained; eight actor streams reduce nominal replay reuse to eight.

![Curves](learning_curves.png)
