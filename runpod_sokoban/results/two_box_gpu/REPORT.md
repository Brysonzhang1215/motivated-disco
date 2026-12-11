# Sokoban pilot

Disco103, MLP512x512; 4 frame(s). 5,000,023 training steps; 20.8 minutes; one seed. 256 training levels, 128 disjoint validation levels, 2 boxes and a 120-step limit.

| Validation metric | Untrained | Trained |
|---|---:|---:|
| Solved levels | 4.7% | 0.8% |
| Maximum boxes on targets | 0.38/2 | 0.30/2 |
| Task return | -11.03 | -11.68 |

Final greedy solve rate: 0.0%. Training-level greedy solve rate: 0.0%.

Box placement is a diagnostic, not puzzle success. This pilot is not a statistical method comparison. All Disco103 heads/rule retained; 2 actor streams, batch64, 0 fresh trajectories per batch. Nominal reuse 32.

Full original Disco103 rule and heads; encoder fidelity to the published Sokoban backbone is unverified.

Two-box curriculum is an explicitly easier development stage, not an official four-box benchmark result.

![Curves](learning_curves.png)
