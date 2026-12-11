"""Learn an intrinsic reward through agent updates made by the released Disco103 rule."""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl.update_rules.disco import DiscoUpdateRule

from disco_experiments.intrinsic import (
    Lifetime, Trainable, apply_gradient, bootstrapped_returns, chunk_rollout,
    history_network, learning_rollout, masked_mean, policy_loss, zero_memory,
)


class FrozenRule(NamedTuple):
    params: Any


class IntrinsicModels(NamedTuple):
    rule: FrozenRule
    reward: Trainable
    lifetime: Trainable


def verify_frozen_rule(models, released):
    """Also check the tree, dtype and bits when loading a discovery for transfer."""
    if not isinstance(models, IntrinsicModels) or not isinstance(models.rule, FrozenRule):
        raise ValueError("Expected an intrinsic-only checkpoint with a frozen Disco103 rule")
    stored, structure = jax.tree.flatten(models.rule.params)
    original, expected = jax.tree.flatten(released)
    if structure != expected:
        raise ValueError("Frozen Disco103 parameter tree differs from the release")
    for actual, reference in zip(stored, original, strict=True):
        a, b = np.asarray(actual), np.asarray(reference)
        if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
            raise ValueError("Frozen Disco103 parameter differs from the release")


class FrozenIntrinsicDisco:
    def __init__(self, agent, width, reward_lr, lifetime_lr, gamma_life):
        if type(agent.update_rule) is not DiscoUpdateRule:
            raise ValueError("Intrinsic-only discovery requires the released DiscoUpdateRule")
        self.agent = agent
        self.width = width
        self.gamma_life = gamma_life
        actions = int(agent.single_action_spec.maximum) + 1
        self.reward = history_network(width, actions)
        self.lifetime = history_network(width, actions, lifetime_value=True)
        self.reward_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(reward_lr))
        self.lifetime_opt = optax.adam(lifetime_lr)

    def initialize(self, key, example, released):
        reward_key, lifetime_key = jax.random.split(key)
        memory = zero_memory(example.actions.shape[1], self.width)
        reward = self.reward.init(reward_key, example, memory)
        lifetime = self.lifetime.init(lifetime_key, example, memory)
        return IntrinsicModels(FrozenRule(released),
                               Trainable(reward, self.reward_opt.init(reward)),
                               Trainable(lifetime, self.lifetime_opt.init(lifetime)))

    def meta_step(self, support_collector, query_collector, inner_length):
        agent = self.agent

        @jax.jit
        def update(models, state, key, lifetime_ends):
            support_key, learner_key, query_key = jax.random.split(key, 3)
            actor, env, ts, support, _, _ = support_collector(
                state.learner.params, state.actor, state.env_state, state.timestep, support_key)
            rule = jax.lax.stop_gradient(models.rule.params)

            def adapt(reward_params):
                rewards, memory = self.reward.apply(reward_params, support, state.reward_memory)
                batches = chunk_rollout(learning_rollout(support, rewards), inner_length)
                keys = jax.random.split(learner_key, batches.actions.shape[0])

                def learn(learner, item):
                    batch, rng = item
                    # Keep the derivative from generated rewards through the fixed targets.
                    learner, _, logs = agent.learner_step(
                        rng, batch, learner, batch.first_state(time_axis=0), rule,
                        is_meta_training=True)
                    return learner, logs["global_update_norm"]

                learner, changes = jax.lax.scan(learn, state.learner, (batches, keys))
                return learner.params, (learner, memory, rewards, changes.mean())

            params, reward_pullback, (learner, memory, rewards, agent_update) = jax.vjp(
                adapt, models.reward.params, has_aux=True)
            actor, env, ts, query, _, _ = query_collector(
                jax.lax.stop_gradient(params), actor, env, ts, query_key)
            query_rewards, reward_memory = self.reward.apply(models.reward.params, query, memory)
            experience = jax.tree.map(lambda a, b: jnp.concatenate((a[:-1], b)), support, query)
            active = experience.discounts[:-1] > 0
            query_length = query.actions.shape[0] - 1

            def lifetime_loss(value_params):
                values, value_memory = self.lifetime.apply(value_params, experience, state.value_memory)
                bootstrap = jnp.where(lifetime_ends, 0.0, values[-1])
                returns = bootstrapped_returns(experience.rewards[1:], active, jnp.ones_like(active),
                                               bootstrap, self.gamma_life)
                advantage = jax.lax.stop_gradient(returns) - values[:-1]
                return 0.5 * masked_mean(advantage**2, active), (advantage[-query_length:], value_memory)

            (loss, (advantage, value_memory)), value_grad = jax.value_and_grad(
                lifetime_loss, has_aux=True)(models.lifetime.params)
            query_data = learning_rollout(query, query_rewards)
            policy_grad = jax.grad(lambda theta: policy_loss(agent, theta, query_data, advantage))(params)
            reward_grad, = reward_pullback(policy_grad)
            updated = IntrinsicModels(models.rule,
                                      apply_gradient(models.reward, reward_grad, self.reward_opt),
                                      apply_gradient(models.lifetime, value_grad, self.lifetime_opt))
            state = Lifetime(learner, reward_memory, value_memory, env, ts, actor)
            intrinsic = jnp.concatenate((rewards, query_rewards))
            metrics = dict(agent_update=agent_update, reward_grad=optax.global_norm(reward_grad),
                           lifetime_grad=optax.global_norm(value_grad), lifetime_loss=loss,
                           intrinsic_mean=masked_mean(intrinsic, active),
                           intrinsic_second_moment=masked_mean(intrinsic**2, active),
                           steps=active.sum(), query_external=query.rewards[1:].sum(),
                           external=experience.rewards[1:].sum())
            return updated, state, metrics

        return update
