"""DiscoRL with a lifetime-trained recurrent reward and an intrinsic outer critic."""
from dataclasses import replace
from collections.abc import Mapping
from typing import Any, NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import optax
from disco_rl import types
from disco_rl.networks import meta_nets
from disco_rl.update_rules.disco import DiscoUpdateRule


def flat_observations(observations):
    """The release uses an array for Catch and a named sensor for Sokoban."""
    obs = observations["observation"] if isinstance(observations, Mapping) else observations
    return obs.reshape((*obs.shape[:2], -1))


class ContextDiscoRule(DiscoUpdateRule):
    """Expose the observation and auxiliary next-policy prediction to both Disco LSTMs."""

    def __init__(self, settings, observation_spec, num_actions, context_width=8):
        super().__init__(**settings)
        self.observation_spec = observation_spec
        self.num_actions = num_actions
        self.context_width = context_width
        net = dict(settings.net)
        options = net["input_option"]
        context = types.TransformConfig(source="observations/context", transforms=("drop_last",))
        net["input_option"] = replace(options, base=(context, *options.base))

        def meta_network(inputs, axis_name):
            obs = flat_observations(inputs.observations)
            aux = jax.nn.softmax(inputs.agent_out["aux_pi"], axis=-1)
            features = jnp.concatenate((obs, aux.reshape((*obs.shape[:2], -1))), axis=-1)
            embedding = jnp.tanh(hk.Linear(context_width, name="observation_aux")(
                jax.lax.stop_gradient(features)))
            extended = inputs.replace(observations={"context": embedding})
            return meta_nets.LSTM(**net)(extended, axis_name)

        self._eta_init_fn, self._eta_apply = hk.transform_with_state(meta_network)

    def _get_dummy_input(self, **kwargs):
        inputs = super()._get_dummy_input(**kwargs)
        shape = inputs.actions.shape
        inputs.observations = {"observation": jnp.zeros((*shape, *self.observation_spec.shape))}
        inputs.agent_out["aux_pi"] = jnp.zeros((*shape, self.num_actions, self.num_actions))
        return inputs

    def from_disco103(self, key, released):
        """A zero input weight for each new feature preserves the original targets at init."""
        params, _ = self.init_params(key)
        widened = {"lstm/lstm/linear", "lstm/~/meta_lstm/~unroll/mlp_2/~/linear_0"}
        if params.keys() - {"observation_aux"} != released.keys():
            raise ValueError("Unexpected Disco103 module layout")
        for name, leaves in released.items():
            for leaf, value in leaves.items():
                if name in widened and leaf == "w":
                    value = jnp.pad(value, ((self.context_width, 0), (0, 0)))
                if value.shape != params[name][leaf].shape:
                    raise ValueError(f"Disco103 shape mismatch in {name}/{leaf}")
                params[name][leaf] = value
        return params


def zero_memory(batch, width):
    zeros = jnp.zeros((batch, width), dtype=jnp.float32)
    return hk.LSTMState(hidden=zeros, cell=zeros)


def history_network(width, num_actions, *, lifetime_value=False):
    """Causal transition encoder. Its memory spans episodes within a fresh agent lifetime."""
    def unroll(experience, memory):
        obs = flat_observations(experience.observations)
        encoded = jnp.tanh(hk.Linear(width, name="encode_observation")(obs))
        actions = jax.nn.one_hot(experience.actions[:-1], num_actions)
        reward = experience.rewards[1:, :, None]
        terminal = (experience.discounts[1:, :, None] == 0).astype(encoded.dtype)
        features = jnp.concatenate((encoded[:-1], actions, reward, terminal, encoded[1:]), -1)
        valid = experience.discounts[:-1] > 0  # explicit LAST -> FIRST reset has no action
        core = hk.LSTM(width)

        def step(state, item):
            transition, active = item
            _, proposed = core(transition, state)
            state = jax.tree.map(lambda new, old: jnp.where(active[:, None], new, old),
                                 proposed, state)
            return state, state.hidden

        new_memory, hiddens = hk.scan(step, memory, (features, valid))
        if lifetime_value:
            # V_t sees the history before a_t. r_{t+1} first enters V_{t+1}.
            history = jnp.concatenate((memory.hidden[None], hiddens), axis=0)
            values = hk.Linear(1, name="lifetime_value")(jnp.concatenate((history, encoded), -1))
            return values[..., 0], new_memory
        rewards = jnp.tanh(hk.Linear(1, name="intrinsic_reward")(hiddens)[..., 0])
        return jnp.where(valid, rewards, 0.0), new_memory

    return hk.without_apply_rng(hk.transform(unroll))


def outer_value_network(width):
    def values(observations):
        flat = flat_observations(observations)
        return hk.nets.MLP([width, width, 1], name="outer_value")(flat)[..., 0]

    return hk.without_apply_rng(hk.transform(values))


def learning_rollout(experience, intrinsic_rewards):
    """Install the only reward channel available to Disco, including its Q/advantage targets."""
    if intrinsic_rewards.shape != experience.rewards[1:].shape:
        raise ValueError("Expected one generated reward per transition")
    rewards = jnp.concatenate((jnp.zeros_like(intrinsic_rewards[:1]), intrinsic_rewards), axis=0)
    return experience.replace(rewards=rewards)


def bootstrapped_returns(rewards, active, continues, bootstrap, gamma):
    """Discount physical transitions only. 'continues' selects episode or lifetime horizon."""
    def step(carry, inputs):
        reward, valid, continuation = inputs
        target = jnp.where(valid, reward + gamma * continuation * carry, carry)
        return target, target

    _, returns = jax.lax.scan(step, bootstrap, (rewards, active, continues), reverse=True)
    return returns


def masked_mean(values, mask):
    return jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(mask.sum(), 1)


class Trainable(NamedTuple):
    params: Any
    optimizer: Any


def apply_gradient(model, gradient, optimizer):
    updates, state = optimizer.update(gradient, model.optimizer, model.params)
    return Trainable(optax.apply_updates(model.params, updates), state)


class MetaModels(NamedTuple):
    rule: Trainable
    reward: Trainable
    lifetime: Trainable
    critic: Trainable


class Lifetime(NamedTuple):
    learner: Any
    reward_memory: hk.LSTMState
    value_memory: hk.LSTMState
    env_state: Any
    timestep: types.EnvironmentTimestep
    actor: Any


def policy_loss(agent, params, rollout, advantage):
    outputs, _ = agent.unroll_net(params, rollout.first_state(time_axis=0), rollout)
    logp = jax.nn.log_softmax(outputs["logits"][:-1])
    chosen = jnp.take_along_axis(logp, rollout.actions[:-1, :, None], axis=-1)[..., 0]
    return -masked_mean(chosen * jax.lax.stop_gradient(advantage), rollout.discounts[:-1] > 0)


def chunk_rollout(rollout, steps):
    """Consecutive T+1 slices share only the bootstrap observation/action."""
    count, remainder = divmod(rollout.actions.shape[0] - 1, steps)
    if not count or remainder:
        raise ValueError("Support length must be a positive multiple of the inner rollout")
    indices = steps * jnp.arange(count)[:, None] + jnp.arange(steps + 1)
    return jax.tree.map(lambda x: x[indices], rollout)


class IntrinsicDisco:
    """Two separate meta-gradients through the same sequence of official Disco agent updates."""

    def __init__(self, agent, width, rule_lr, reward_lr, value_lr, gamma_life, gamma_outer):
        self.agent = agent
        self.width = width
        actions = int(agent.single_action_spec.maximum) + 1
        self.reward = history_network(width, actions)
        self.lifetime = history_network(width, actions, lifetime_value=True)
        self.critic = outer_value_network(width)
        self.rule_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rule_lr))
        self.reward_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(reward_lr))
        self.value_opt = optax.adam(value_lr)
        self.gamma_life = gamma_life
        self.gamma_outer = gamma_outer

    def initialize(self, key, example, released):
        rule_key, reward_key, life_key, critic_key = jax.random.split(key, 4)
        memory = zero_memory(example.actions.shape[1], self.width)
        rule = self.agent.update_rule.from_disco103(rule_key, released)
        reward = self.reward.init(reward_key, example, memory)
        life = self.lifetime.init(life_key, example, memory)
        critic = self.critic.init(critic_key, example.observations)
        return MetaModels(Trainable(rule, self.rule_opt.init(rule)),
                          Trainable(reward, self.reward_opt.init(reward)),
                          Trainable(life, self.value_opt.init(life)),
                          Trainable(critic, self.value_opt.init(critic)))

    def meta_step(self, support_collector, query_collector, inner_length):
        agent = self.agent
        def update(models, state, key, lifetime_ends):
            skey, lkey, qkey = jax.random.split(key, 3)
            actor, env_state, ts, support, _, _ = support_collector(
                state.learner.params, state.actor, state.env_state, state.timestep, skey)

            def adapt(rule, reward_params):
                intrinsic, memory = self.reward.apply(reward_params, support, state.reward_memory)
                batches = chunk_rollout(learning_rollout(support, intrinsic), inner_length)
                keys = jax.random.split(lkey, batches.actions.shape[0])

                def learn(learner, item):
                    batch, rng = item
                    learner, _, logs = agent.learner_step(
                        rng, batch, learner, batch.first_state(time_axis=0), rule,
                        is_meta_training=True)
                    return learner, logs["global_update_norm"]

                learner, changes = jax.lax.scan(learn, state.learner, (batches, keys))
                return learner.params, (learner, memory, intrinsic, changes)

            # Only the adapted policy is a differentiable output. Sample a fresh query
            # with that policy, then supply separate policy-gradient cotangents below.
            params, pullback, (learner, memory, support_intrinsic, changes) = jax.vjp(
                adapt, models.rule.params, models.reward.params, has_aux=True)
            actor, env_state, ts, query, _, _ = query_collector(
                jax.lax.stop_gradient(params), actor, env_state, ts, qkey)
            query_intrinsic, reward_memory = self.reward.apply(models.reward.params, query, memory)
            all_data = jax.tree.map(lambda a, b: jnp.concatenate((a[:-1], b), 0), support, query)
            intrinsic = jnp.concatenate((support_intrinsic, query_intrinsic), axis=0)
            clean = learning_rollout(all_data, intrinsic)
            active = clean.discounts[:-1] > 0
            query_length = query.actions.shape[0] - 1

            def critic_loss(critic_params):
                values = self.critic.apply(critic_params, clean.observations)
                targets = bootstrapped_returns(clean.rewards[1:], active, clean.discounts[1:],
                                               jnp.where(lifetime_ends, 0., values[-1]),
                                               self.gamma_outer)
                advantages = jax.lax.stop_gradient(targets) - values[:-1]
                return 0.5 * masked_mean(jnp.square(advantages), active), advantages[-query_length:]

            def lifetime_loss(life_params):
                values, value_memory = self.lifetime.apply(life_params, all_data, state.value_memory)
                targets = bootstrapped_returns(all_data.rewards[1:], active, jnp.ones_like(active),
                                               jnp.where(lifetime_ends, 0., values[-1]),
                                               self.gamma_life)
                advantages = jax.lax.stop_gradient(targets) - values[:-1]
                return (0.5 * masked_mean(jnp.square(advantages), active),
                        (advantages[-query_length:], value_memory))

            (critic_error, a_int), critic_grad = jax.value_and_grad(critic_loss, has_aux=True)(
                models.critic.params)
            (life_error, (a_life, value_memory)), life_grad = jax.value_and_grad(
                lifetime_loss, has_aux=True)(models.lifetime.params)
            clean_query = learning_rollout(query, query_intrinsic)
            pg = jax.grad(lambda theta, adv: policy_loss(agent, theta, clean_query, adv))
            rule_grad, _ = pullback(pg(params, a_int))
            _, reward_grad = pullback(pg(params, a_life))

            new_models = MetaModels(
                apply_gradient(models.rule, rule_grad, self.rule_opt),
                apply_gradient(models.reward, reward_grad, self.reward_opt),
                apply_gradient(models.lifetime, life_grad, self.value_opt),
                apply_gradient(models.critic, critic_grad, self.value_opt))
            new_state = Lifetime(learner, reward_memory, value_memory, env_state, ts, actor)
            metrics = dict(agent_update=changes.mean(), rule_grad=optax.global_norm(rule_grad),
                           reward_grad=optax.global_norm(reward_grad),
                           forward_lstm_grad=optax.global_norm(rule_grad["lstm/~/meta_lstm/~unroll/lstm/linear"]),
                           backward_lstm_grad=optax.global_norm(rule_grad["lstm/lstm/linear"]),
                           lifetime_grad=optax.global_norm(life_grad), critic_grad=optax.global_norm(critic_grad),
                           lifetime_loss=life_error, critic_loss=critic_error,
                           intrinsic_mean=masked_mean(intrinsic, active),
                           intrinsic_second_moment=masked_mean(intrinsic**2, active),
                           steps=active.sum(), query_external=query.rewards[1:].sum(),
                           external=all_data.rewards[1:].sum())
            return new_models, new_state, metrics

        return jax.jit(update)
