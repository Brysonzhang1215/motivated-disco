# Disco103 Q mathematics audit

Source inspection on 2026-11-15. This audit adds diagnostics only: the released rule, agent, optimizer, architecture, environment and rewards are unchanged. Numerical conformance tests are in `diagnostics/test_q_math.py`; their runtime result is reported separately by the checkpoint-probe report. No implementation defect was established by the source inspection below.

**What the Q log means.** `agent_q_mean` is already in external reward units. It averages all decoded online Q values over time, batches and actions, including the final bootstrap observation and observations marked LAST. It is not selected-action Q or policy-weighted state value. The interval logger then averages these per-update means. Thus a historical interval log and a final checkpoint's valid, selected-action Q are different estimands.

| Stage | Code evidence |
| --- | --- |
| 601 categorical logits, transformed support ±300 | `vendor/disco_rl/disco_rl/agent.py:357–359` |
| Softmax followed by bin expectation | `vendor/disco_rl/disco_rl/value_fns/value_utils.py:512–527` |
| One inverse signed-hyperbolic transform after expectation | `vendor/disco_rl/disco_rl/value_fns/value_utils.py:424–446` |
| Decoding independently over action dimension | `vendor/disco_rl/disco_rl/value_fns/value_utils.py:477–481` |
| Online decoded Q copied to meta output and averaged without valid-state mask | `vendor/disco_rl/disco_rl/update_rules/disco.py:188`, `:318` |
| Interval averages of learner metrics | `diagnostics/disco.py:103–111` |

Writing the transform as

\[
h(x)=\operatorname{sign}(x)(\sqrt{|x|+1}-1)+0.001x,
\qquad Q=h^{-1}\left(\sum_i p_i z_i\right),
\]

the values 40 and 52 correspond to transformed bin means approximately 5.443 and 6.332. They are not raw logits or transformed values accidentally logged as returns. The raw endpoint represented by transformed support 300 is about 58,706. The official decoder is inverse-of-expectation, not expectation-of-inverse; those operations differ for a broad distribution. Tests independently check both the intended operation and that distinction. This nonlinearity does not make a valid Q above the task's true upper bound correct.

**The actual return bound.** Sparse completion reward is +10 on solving, zero otherwise (`diagnostics/env.py:7–19`). A physical move records a terminal reward once; later calls reset with zero reward, or remain terminal with zero reward in evaluation (`runpod_sokoban/disco_experiments/sokoban_env.py:175–203`). The true discounted return of any valid physical state/action therefore lies in [0,10]. On these states, correctly decoded Q above 10 is overestimation regardless of finite-sample MC noise. An unmasked mean including LAST observations alone cannot localize where the excess occurs. This bound concerns the sparse diagnostic environment; do not apply it to an independently configured dense-reward run.

**Retrace and bootstrapping.** Actual Disco uses γ=.997 and λ=.95 (`agent.py:331–332`, `:357`; `update_rules/disco.py:148–149`). The value utility's default γ=.995 is bypassed by this explicit argument. Its target critic is an EMA of parameters with coefficient .9 (`update_rules/disco.py:200–206`). Both online and target state values use the current online policy's probabilities, with their respective decoded action values (`value_utils.py:134–155`, `:485–490`). This is intentional released-code behavior, including the use of online rather than EMA policy probabilities for the target state value.

Let \(\bar Q\) be target-network Q, \(\bar V_t=\sum_a\pi_t(a)\bar Q_t(a)\), \(d_t=\gamma\,\text{env_discount}_{t+1}\) and \(c_t=\lambda\min(1,\pi_t(a_t)/\mu_t(a_t))\). The independent reference used by the tests is

\[
G_{T-1}=r_{T-1}+d_{T-1}\bar V_T,\quad
G_t=r_t+d_t[\bar V_{t+1}+c_{t+1}(G_{t+1}-\bar Q_{t+1}(a_{t+1}))].
\]

The released implementation constructs exactly this raw-unit path by prepending a dummy zero reward/discount for the RLAX API and dropping the dummy result (`value_utils.py:359–393`). Terminal and time-limit LAST transitions set the environmental discount to zero, so the final target is exactly the final reward even with arbitrarily high next-state Q. Future reset rewards cannot cross that zero discount. Finite rollout ends that are not terminal correctly retain a bootstrap. Timeout handling is episodic here: changing it to continuing-task bootstrapping would change the environment convention and is outside this diagnosis.

Rewards are attached to the action that produced them: `rollout.rewards[1:]` and `discounts[1:]` feed targets, while `discounts[:-1]>0` masks the originating LAST/dummy action out of optimization (`agent.py:211–225`, `:242`, `:258–269`). The adapter preserves final reward and LAST flag when replacing the LAST observation with a reset observation (`sokoban_env.py:194–201`), which is harmless for scalar Q bootstrap because its discount is zero. Frame-stack reset is handled separately by the adapter.

Correct bootstrapped targets need not satisfy the true-return bound while the critic is wrong. For two transitions with rewards [0,10], final discount zero, on-policy ratios and flat target Q=V=50, Retrace yields [11.964,10] at λ=.95. At λ=1 it yields the Monte Carlo returns [9.97,10]. Thus observing a target above 10 does not by itself prove a target bug. There is no max-over-Q operator in this scalar Retrace/V path, so classic maximization bias should not be asserted without evidence.

**Transformation in the critic loss is applied once.** The raw target is `stop_gradient(Q_online + (G−Q_online))`; it is then transformed once, projected to 2-hot bins, and used in cross entropy (`value_utils.py:597–617`, `:563–575`; `update_rules/disco.py:304–314`). Retrace bootstrap gradients are stopped (`value_utils.py:365–369`). The tests check this with independent target probabilities and a bootstrap-gradient probe.

**How Q errors could affect policy targets.** Raw advantage is `G−V_target`, while per-action QV advantage is `Q_target−V_target` (`value_utils.py:395–405`). These values, their EMA-normalized forms, online V and target Q feed the pretrained meta-network (`update_rules/disco.py:162–169`, `:349–357`, `:415–425`). Uniformly high values can still have tiny action differences; a successful terminal action has `G=10`, hence negative raw advantage when target V>10. This is a testable mechanism for weak successful-action targets, not proof that the pretrained rule reacts monotonically to advantage. The meta-network also uses rewards, behavior/current policies, learned y/z predictions and recurrence. Frozen paired probes must measure target-policy changes with actual versus diagnostic corrected value features while preserving the rule.

**Evidence limits and next measurements.** Compare valid selected-action Q and current-policy V to discounted returns on complete episodes, showing successful and failed subsets separately and pooled. Conditioning on success creates selection bias, so a difference from one realized return is not by itself expected-value miscalibration. Q>10 on valid states is a stricter result. For incomplete replay fragments, distinguish their observed partial returns from full Monte Carlo returns. Report value spread/ranking and successful-action target probability alongside absolute Q, policy KL and entropy. Checkpoint probes can establish association and sensitivity; they cannot establish training improvement without a later single-hypothesis intervention.
