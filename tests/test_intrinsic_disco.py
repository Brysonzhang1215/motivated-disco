"""Reward isolation, temporal alignment and actual higher-order learning through Disco."""
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types

from disco_experiments.agents import load_disco103
from disco_experiments.intrinsic import (
    ContextDiscoRule, IntrinsicDisco, bootstrapped_returns, chunk_rollout,
    history_network, learning_rollout, zero_memory,
)
from disco_experiments.intrinsic_experiment import dummy_rollout, make_lifetime
from disco_experiments.release_train import build, collect_fn


def trajectory():
    actions = jnp.array([[0], [1], [1], [0], [1], [0]])
    obs = jnp.arange(12, dtype=jnp.float32).reshape(6, 1, 2) / 12
    return types.ActorRollout(
        observations={"observation": obs}, actions=actions,
        discounts=jnp.array([[1], [1], [0], [1], [1], [1]], bool),
        rewards=jnp.array([[99], [0], [10], [0], [0], [1]], jnp.float32),
        agent_outs={}, states={}, logits=jnp.zeros((6, 1, 2)))


def test_intrinsic_and_lifetime_memory_are_causal_and_survive_rollout_boundaries():
    data = trajectory()
    changed = data.replace(rewards=data.rewards.at[2].set(-10))
    memory = zero_memory(1, 8)
    for lifetime in (False, True):
        network = history_network(8, 2, lifetime_value=lifetime)
        params = network.init(jax.random.PRNGKey(8), data, memory)
        original, final = network.apply(params, data, memory)
        perturbed, _ = network.apply(params, changed, memory)
        first_affected = 2 if lifetime else 1
        np.testing.assert_array_equal(original[:first_affected], perturbed[:first_affected])
        assert not np.allclose(original[first_affected], perturbed[first_affected])
        left = jax.tree.map(lambda x: x[:3], data)
        right = jax.tree.map(lambda x: x[2:], data)
        first, mid = network.apply(params, left, memory)
        second, end = network.apply(params, right, mid)
        combined = jnp.concatenate((first[:-1] if lifetime else first, second))
        np.testing.assert_allclose(original, combined, atol=1e-6)
        np.testing.assert_allclose(final.cell, end.cell, atol=1e-6)
        if not lifetime:
            assert original[2, 0] == 0  # LAST -> FIRST is an explicit reset slot.


def test_reward_channel_and_return_horizons():
    raw = trajectory()
    generated = jnp.array([[1], [2], [0], [3], [4]], jnp.float32)
    clean = learning_rollout(raw, generated)
    changed = learning_rollout(raw.replace(rewards=raw.rewards * -100), generated)
    for a, b in zip(jax.tree.leaves(clean), jax.tree.leaves(changed), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(clean.rewards[:, 0], [0, 1, 2, 0, 3, 4])
    active = clean.discounts[:-1]
    episodic = bootstrapped_returns(generated, active, clean.discounts[1:], jnp.array([5.]), 1.)
    lifetime = bootstrapped_returns(raw.rewards[1:], active, jnp.ones_like(active), jnp.zeros(1), 1.)
    np.testing.assert_array_equal(episodic[:, 0], [3, 2, 12, 12, 9])
    np.testing.assert_array_equal(lifetime[:, 0], [11, 11, 1, 1, 1])
    batches = chunk_rollout(jax.tree.map(lambda x: x[:5], clean), 2)
    np.testing.assert_array_equal(batches.rewards[:, 1:, 0], [[1, 2], [0, 3]])


def test_external_query_reward_only_trains_lifetime_and_reward_when_intrinsic_is_fixed():
    env, agent = build({"rows": 5, "columns": 5}, {"actor_streams": 2, "learning_rate": 3e-4})
    original_rule = agent.update_rule
    agent.update_rule = ContextDiscoRule(agent.settings.update_rule,
                                         env.single_observation_spec()["observation"], 3)
    model = IntrinsicDisco(agent, 8, 1e-4, 1e-3, 1e-3, .999, .997)
    keys = jax.random.split(jax.random.PRNGKey(108), 4)
    released = load_disco103()
    models = jax.jit(model.initialize)(keys[0], dummy_rollout(env), released)
    _, state = make_lifetime(env, agent, 8)(keys[1])
    collect = collect_fn(env, agent, 4)
    _, _, _, batch, _, _ = collect(state.learner.params, state.actor, state.env_state,
                                   state.timestep, keys[2])
    # With identical reward inputs, the added zero-initialized channels reproduce Disco targets.
    def targets(rule, phi):
        agent.update_rule = rule
        _, _, logs = jax.jit(lambda learner, data: agent.learner_step(
            keys[3], data, learner, state.actor, phi, is_meta_training=False))(state.learner, batch)
        return logs["meta_out"]

    extended_rule = agent.update_rule
    original = targets(original_rule, released)
    extended = targets(extended_rule, models.rule.params)
    for head in ("pi", "y", "z", "q_target"):
        np.testing.assert_allclose(original[head], extended[head], rtol=2e-5, atol=2e-5)

    # Keep the generated reward identical in both interventions but differentiable in
    # its own parameters. Only the raw final query reward varies.
    reward_apply = model.reward.apply
    model.reward = model.reward._replace(apply=lambda p, data, memory: reward_apply(
        p, data.replace(rewards=jnp.zeros_like(data.rewards)), memory))
    def collector(perturb_query):
        def sample(params, actor, wrapped, ts, key):
            environment, bonus = wrapped
            actor, environment, ts, data, rewards, ends = collect(params, actor, environment, ts, key)
            if perturb_query:
                data = data.replace(rewards=data.rewards.at[-1].add(bonus))
            return actor, (environment, bonus), ts, data, rewards, ends
        return sample

    update = model.meta_step(collector(False), collector(True), inner_length=2)
    def intervene(bonus):
        modified = state._replace(env_state=(state.env_state, jnp.float32(bonus)))
        return update(models, modified, keys[3], True)
    plus, positive_state, plus_metrics = intervene(10.)
    repeated, repeated_state, _ = intervene(10.)
    minus, negative_state, minus_metrics = intervene(-10.)
    # GPU reductions can vary by a few float32 ULPs even for identical inputs.
    # Apply the same tight tolerance to the repeat control and reward intervention.
    for a, repeat, b in zip(
            jax.tree.leaves((plus.rule, plus.critic, positive_state.learner)),
            jax.tree.leaves((repeated.rule, repeated.critic, repeated_state.learner)),
            jax.tree.leaves((minus.rule, minus.critic, negative_state.learner)), strict=True):
        np.testing.assert_allclose(a, repeat, rtol=2e-6, atol=2e-12)
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-12)
    for name in ("forward_lstm_grad", "backward_lstm_grad", "rule_grad", "reward_grad",
                 "lifetime_grad", "critic_grad"):
        assert np.isfinite(plus_metrics[name]) and plus_metrics[name] > 0, name
    for a, b in ((plus.reward, minus.reward), (plus.lifetime, minus.lifetime)):
        assert any(not np.allclose(x, y, rtol=2e-6, atol=2e-12)
                   for x, y in zip(jax.tree.leaves(a.params), jax.tree.leaves(b.params), strict=True))
    assert plus_metrics["query_external"] != minus_metrics["query_external"]

    # Probe only the new direct inputs. All other agent outputs, Q targets,
    # rewards and the initial rule memory stay fixed.
    inputs = extended_rule._get_dummy_input(include_behaviour_out=True, include_agent_adv=True)
    def prediction(obs, auxiliary):
        changed = inputs.replace(observations={"observation": obs},
                                 agent_out={**inputs.agent_out, "aux_pi": auxiliary})
        result, _ = extended_rule._eta_apply(plus.rule.params, state.learner.meta_state["rnn_state"],
                                             None, changed, axis_name=None)
        return result["y"]
    predict = jax.jit(prediction)
    obs, auxiliary = inputs.observations["observation"], inputs.agent_out["aux_pi"]
    reference = predict(obs, auxiliary)
    assert not np.array_equal(reference, predict(obs + 1, auxiliary))
    assert not np.array_equal(reference, predict(obs, auxiliary.at[..., 0].set(5.)))
