"""Independent numerical conformance checks for the released Disco Q path.

No network/optimizer/rule implementation is changed. NumPy references use raw
reward units and explicit recurrences, rather than calling the target routine
again to manufacture the expected answer.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from disco_rl import types
from disco_rl.value_fns import value_utils

GAMMA = .997
LAMBDA = .95
EPS = .001
BINS = np.arange(-300., 301., dtype=np.float64)


def reference_h(x):
    x = np.asarray(x, np.float64)
    return np.sign(x) * (np.sqrt(np.abs(x) + 1.) - 1.) + EPS * x


def reference_inverse_h(x):
    x = np.asarray(x, np.float64)
    z = (np.sqrt(1. + 4. * EPS * (np.abs(x) + 1. + EPS)) - 1.) / (2. * EPS)
    return np.sign(x) * (z * z - 1.)


def logits_at_transformed_values(values):
    """Explicit integer-grid 2-hot construction, independent of RLAX helpers."""
    values = np.asarray(values, np.float64)
    flat = np.clip(values.reshape(-1), -300., 300.) + 300.
    lo = np.floor(flat).astype(int)
    hi = np.ceil(flat).astype(int)
    frac = flat - lo
    probs = np.zeros((flat.size, 601), np.float64)
    probs[np.arange(flat.size), lo] += 1. - frac
    probs[np.arange(flat.size), hi] += frac
    logits = np.log(np.maximum(probs, 1e-35)).reshape(values.shape + (601,))
    return jnp.asarray(logits, jnp.float32)


def logits_at_raw_values(values):
    return logits_at_transformed_values(reference_h(values))


def reference_retrace(rewards, discounts, rho, target_values, target_q, actions,
                      gamma=GAMMA, lambda_=LAMBDA):
    """Raw-unit Retrace, using the NEXT action's c coefficient in correction."""
    rewards = np.asarray(rewards, np.float64)
    d = np.asarray(discounts, np.float64) * gamma
    values = np.asarray(target_values, np.float64)
    q = np.asarray(target_q, np.float64)
    actions = np.asarray(actions)
    c = lambda_ * np.minimum(np.asarray(rho, np.float64), 1.)
    answer = np.empty_like(rewards)
    answer[-1] = rewards[-1] + d[-1] * values[-1]
    for t in range(len(rewards) - 2, -1, -1):
        next_qa = q[t + 1, np.arange(q.shape[1]), actions[t + 1]]
        answer[t] = rewards[t] + d[t] * (
            values[t + 1] + c[t + 1] * (answer[t + 1] - next_qa))
    return answer


def estimate(rewards, discounts, rho, online_q, target_q, pi, actions,
             gamma=GAMMA, lambda_=LAMBDA):
    online_q = np.asarray(online_q, np.float32)
    target_q = np.asarray(target_q, np.float32)
    pi = np.asarray(pi, np.float32)
    return value_utils.estimate_q_values(
        jnp.asarray(rewards, jnp.float32), jnp.asarray(actions, jnp.int32),
        jnp.asarray(discounts, jnp.float32), jnp.asarray(rho, jnp.float32),
        jnp.asarray(np.sum(pi * online_q, axis=-1)),
        jnp.asarray(np.sum(pi * target_q, axis=-1)),
        jnp.asarray(online_q), jnp.asarray(target_q),
        discount=gamma, lambda_=lambda_)


def test_categorical_decoder_and_inverse_transform_are_in_raw_reward_units():
    raw = np.array([[-52., -10., 0., 1., 10., 40., 52.]], np.float64)
    logits = logits_at_raw_values(raw)
    transformed = value_utils.value_logits_to_scalar(logits, 300.)
    decoded = value_utils.get_values_from_net_outs(logits, True, 300., True)
    np.testing.assert_allclose(transformed, reference_h(raw), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(decoded, raw, atol=3e-4, rtol=3e-5)
    # A reported raw Q=40 is encoded near5.44, not near40.
    assert 5.4 < float(transformed[0, 5]) < 5.5
    assert 39.99 < float(decoded[0, 5]) < 40.01


def test_support_300_is_transformed_support_not_a_raw_q_cap():
    logits = logits_at_transformed_values(np.array([[300.]]))
    raw = value_utils.get_values_from_net_outs(logits, True, 300., True)
    np.testing.assert_allclose(raw, reference_inverse_h([[300.]]), atol=.1, rtol=2e-5)
    assert float(raw[0, 0]) > 58000.


def test_decoder_inverts_the_bin_expectation_not_each_bin_before_averaging():
    probs = np.zeros((1, 1, 601), np.float64)
    probs[..., 300] = .5  # transformed0
    probs[..., 304] = .5  # transformed4
    logits = jnp.asarray(np.log(np.maximum(probs, 1e-35)), jnp.float32)
    actual = value_utils.get_values_from_net_outs(logits, True, 300., True)
    intended = reference_inverse_h(2.)
    alternative = .5 * reference_inverse_h(0.) + .5 * reference_inverse_h(4.)
    np.testing.assert_allclose(actual, intended, atol=2e-4, rtol=2e-5)
    assert abs(float(actual[0, 0]) - float(alternative)) > 3.


def test_q_loss_td_is_raw_unit_then_target_is_transformed_exactly_once():
    logits = logits_at_raw_values(np.array([[3.]]))
    current = value_utils.get_values_from_net_outs(logits, True, 300., True)
    td = 10. - current
    actual = value_utils.value_loss_from_td(logits, td, True, True, 300.)
    target_probabilities = np.exp(np.asarray(logits_at_raw_values([[10.]]), np.float64))
    target_probabilities /= target_probabilities.sum(axis=-1, keepdims=True)
    log_probs = np.asarray(jax.nn.log_softmax(logits), np.float64)
    expected = -(target_probabilities * log_probs).sum(axis=-1)
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-5)


def test_all_action_q_mean_is_not_taken_action_q_or_policy_state_value():
    raw_q = np.broadcast_to(np.array([2., 8., 3., 1.]), (2, 1, 4)).copy()
    pi = np.broadcast_to(np.array([.7, .1, .1, .1]), (2, 1, 4)).copy()
    values, decoded_q = value_utils.extract_scalar_values_from_net_out(
        None, logits_at_raw_values(raw_q), jnp.asarray(np.log(pi), jnp.float32), True, 300., True)
    # The inverse has cancellation near zero in float32 (e.g. raw8 may decode
    # as7.99963). This is numerical precision, not categorical projection error.
    np.testing.assert_allclose(decoded_q, raw_q, atol=1e-3, rtol=2e-5)
    np.testing.assert_allclose(values, [[2.6], [2.6]], atol=1e-3, rtol=2e-5)
    assert abs(float(decoded_q.mean()) - float(values.mean())) > .8
    assert abs(float(decoded_q[..., 0].mean()) - float(values.mean())) > .5


def test_retrace_matches_independent_raw_unit_reference_including_off_policy_rho():
    target_q = np.array([
        [3., 5., 7.], [11., 13., 17.], [19., 23., 29.],
        [31., 37., 41.], [43., 47., 53.], [59., 61., 67.]], np.float32)[:, None, :]
    online_q = target_q + .4
    pi = np.broadcast_to(np.array([.2, .3, .5], np.float32), target_q.shape)
    actions = np.array([[0], [1], [2], [1], [0]], np.int32)
    r = np.array([[0.], [10.], [0.], [0.], [0.]], np.float32)
    d = np.array([[1.], [0.], [1.], [1.], [0.]], np.float32)
    rho = np.array([[.2], [1.6], [.8], [.3], [1.]], np.float32)
    target_v = (pi * target_q).sum(-1)
    expected = reference_retrace(r, d, rho, target_v, target_q, actions)
    out = estimate(r, d, rho, online_q, target_q, pi, actions)
    selected_online = np.take_along_axis(online_q[:-1], actions[..., None], axis=-1)[..., 0]
    np.testing.assert_allclose(out.q_target, expected, atol=1e-5, rtol=2e-6)
    np.testing.assert_allclose(out.q_td, expected - selected_online, atol=1e-5, rtol=2e-6)
    np.testing.assert_allclose(out.adv, expected - target_v[:-1], atol=1e-5, rtol=2e-6)
    np.testing.assert_allclose(out.qv_adv, target_q - target_v[..., None], atol=1e-5, rtol=2e-6)


@pytest.mark.parametrize('final_reward', [0., 10.])
def test_terminal_or_timeout_has_zero_bootstrap_even_with_huge_next_q(final_reward):
    q = np.array([[[30., 50.]], [[1e5, 2e5]]], np.float32)
    pi = np.full_like(q, .5)
    out = estimate([[final_reward]], [[0.]], [[1.]], q, q, pi, [[0]])
    np.testing.assert_array_equal(out.q_target, [[final_reward]])
    np.testing.assert_array_equal(out.q_td, [[final_reward - 30.]])


def test_rewards_after_reset_cannot_leak_across_the_previous_terminal():
    q = np.full((5, 1, 2), 50., np.float32)
    pi = np.full_like(q, .5)
    actions = np.zeros((4, 1), np.int32)
    # Solve, explicit dummy reset, then another one-action episode.
    discounts = np.array([[1.], [0.], [1.], [0.]], np.float32)
    normal = np.array([[0.], [10.], [0.], [0.]], np.float32)
    changed = normal.copy();changed[-1] = 1000.
    a = estimate(normal, discounts, np.ones((4, 1)), q, q, pi, actions)
    b = estimate(changed, discounts, np.ones((4, 1)), q, q, pi, actions)
    np.testing.assert_array_equal(a.q_target[:2], b.q_target[:2])
    np.testing.assert_array_equal(a.q_target[1], [10.])


def test_actual_learner_aligns_incoming_reward_and_keeps_terminal_action_loss():
    # Exercise the released learner's preprocessing and loss masking with a
    # sentinel rule, avoiding network init, gradients and optimizer updates.
    from types import SimpleNamespace
    from disco_rl import agent as disco_agent

    shape = (5, 1)
    logits = jnp.zeros(shape + (2,))
    rollout = types.ActorRollout(
        observations=jnp.zeros(shape + (1,)),
        actions=jnp.array([[0], [1], [0], [1], [0]], jnp.int32),
        rewards=jnp.array([[999.], [0.], [10.], [0.], [0.]]),
        discounts=jnp.array([[1.], [1.], [0.], [1.], [1.]]),
        agent_outs={'logits': logits}, states={}, logits=logits)
    captured = []

    def sentinel_loss(inputs, meta_out, hyper_params, **kwargs):
        captured.append(inputs)
        # Action1 solves; action2 originates at LAST and only resets. A very
        # large loss on action2 must not enter the optimizer objective.
        return jnp.array([[1.], [3.], [1000.], [5.]]), {}

    fake = SimpleNamespace(
        settings=SimpleNamespace(hyper_params=SimpleNamespace(to_dict=lambda: {})),
        unroll_net=lambda params, state, batch: ({'logits': logits}, state),
        update_rule=SimpleNamespace(
            agent_loss=sentinel_loss,
            agent_loss_no_meta=lambda inputs, meta, hp: (jnp.zeros((4, 1)), {})))
    loss, _ = disco_agent.Agent._loss(fake, {}, {}, {}, rollout, {}, False)
    assert len(captured) == 1
    np.testing.assert_array_equal(captured[0].rewards, [[0.], [10.], [0.], [0.]])
    np.testing.assert_array_equal(captured[0].is_terminal, [[False], [True], [False], [False]])
    np.testing.assert_allclose(loss, (1. + 3. + 5.) / 3., atol=1e-7)


def test_correct_retrace_can_exceed_true_return_bound_when_critic_is_overestimated():
    q = np.full((3, 1, 2), 50., np.float32)
    pi = np.full_like(q, .5)
    r = np.array([[0.], [10.]], np.float32)
    d = np.array([[1.], [0.]], np.float32)
    out = estimate(r, d, np.ones((2, 1)), q, q, pi, np.zeros((2, 1), np.int32))
    np.testing.assert_allclose(out.q_target, [[GAMMA * (50. + LAMBDA * (10. - 50.))], [10.]], atol=1e-5)
    assert float(out.q_target[0, 0]) > 10.
    # With lambda1 and flat action values, the same complete trajectory is MC.
    mc = estimate(r, d, np.ones((2, 1)), q, q, pi, np.zeros((2, 1), np.int32), lambda_=1.)
    np.testing.assert_allclose(mc.q_target, [[GAMMA * 10.], [10.]], atol=1e-5)


def test_q_target_stops_gradients_into_the_bootstrap_network():
    r = jnp.array([[0.], [10.]], jnp.float32)
    d = jnp.array([[1.], [0.]], jnp.float32)
    actions = jnp.zeros((2, 1), jnp.int32)
    q = jnp.ones((3, 1, 2), jnp.float32)
    def target_sum(target_q):
        v = target_q.mean(-1)
        out = value_utils.estimate_q_values(r, actions, d, jnp.ones_like(r),
            q.mean(-1), v, q, target_q, discount=GAMMA, lambda_=LAMBDA)
        return out.q_target.sum()
    grad = jax.grad(target_sum)(q)
    np.testing.assert_array_equal(grad, np.zeros_like(np.asarray(q)))
