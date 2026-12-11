Primary 50k-step matrix completed on Runpod, three seeds per condition.

Frozen official source/weights and original loss/optimizer are intact. Incoming
reward alignment, solved/time-limit LAST transitions, resets and all 384 reverse
solutions passed executed regression checks. A stricter numerical-equivalence test
initially failed because it assumed near-bit equality across two different GPU JIT
compilations. The isolated precision audit measured max parameter error 2.46e-7,
relative parameter L2 error 3.91e-8, Adam-state max error 1.53e-6 and identical meta-state.
The state-specific numerical bounds then passed. The training code did not change.

Fixed two-box at native LR 3e-4: 67 actual successful episodes across the three
50k runs, 2,083 successful-terminal replay exposures, 2,610 learner updates. The
exposure-weighted change in solving-action log probability was -0.000712 per
update. Final-interval policy/target entropies averaged 1.384835/1.384709 nats,
close to the four-action maximum ln(4)=1.386294. Average pi target KL was
0.000326 versus y/z KL 0.128717/0.091424. These are measured symptoms of weak
policy improvement, not proof of a particular cause or license to change Disco's
loss coefficients. Parameter changes were nonzero and all checked state/targets
remained finite. Counterfactual interference probes and one-factor checks follow.
