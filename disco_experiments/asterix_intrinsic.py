"""Replay-aware intrinsic-only meta-learning through the published frozen Disco103.

All numerical execution is Runpod-only. Native trajectories and sampled replay
indices are held fixed in the truncated meta-gradient. Replay restores a stored
reward memory and recomputes 28 burn-in transitions plus 28 learning transitions
with current reward parameters. Gradients stop at the stored memory and at each
10-update window, never at the generated rewards or the fixed rule's outputs.
"""
import hashlib
import json
from typing import NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import types

from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.asterix_env import AsterixBatch, collector
from disco_experiments.asterix_train import build, native_metadata, source_hashes as baseline_sources
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.doorkey_train import digest
from disco_experiments.frozen_intrinsic import FrozenRule, IntrinsicModels, verify_frozen_rule
from disco_experiments.intrinsic import (
    Trainable, apply_gradient, bootstrapped_returns, flat_observations,
    learning_rollout, masked_mean, zero_memory,
)


def tree_digest(tree):
    leaves, structure = jax.tree.flatten(jax.device_get(tree))
    h = hashlib.sha256(str(structure).encode())
    for leaf in leaves:
        array = np.asarray(leaf)
        h.update(str((array.shape, array.dtype)).encode()); h.update(array.tobytes())
    return h.hexdigest()


def source_hashes():
    files = ['disco_experiments/asterix_intrinsic.py',
             'disco_experiments/asterix_intrinsic_discover.py',
             'disco_experiments/asterix_intrinsic_train.py',
             'disco_experiments/asterix_intrinsic_verify.py',
             'disco_experiments/intrinsic.py', 'disco_experiments/frozen_intrinsic.py']
    return baseline_sources() | {name: digest(ROOT / name) for name in files}


def manifest(config, phase):
    assert jax.devices()[0].platform == 'gpu', 'Run numerical work on Runpod'
    assert config['discovery_steps'] == config['lifetimes'] * config['lifetime_steps']
    assert config['replay_burn_in'] == config['rollout_length'] == 28
    assert 0 < config['query_chunks'] < config['inner_steps']
    assert config['intrinsic_rule'] == 'frozen_disco103' and config['reward_mode'] == 'replacement'
    native = native_metadata()
    assert native['commit'] == config['minatar_commit']
    return dict(config=config, phase=phase, source_hashes=source_hashes(), native=native,
                rule_sha256=weight_sha256(), device=jax.devices()[0].device_kind,
                trainable_outer_networks=['intrinsic_reward', 'lifetime_value'],
                rule_architecture='Unmodified published Disco103, no added context or heads',
                reward_mode='Network output replaces the only learner reward channel',
                replay_gradient='Current weights; one 28-transition burn-in; detached stored memory',
                query_updates='Four query collections defer their learner updates into the next ten-update window',
                step_count='All native discovery support/query/warmup actions; reset slots excluded')


def concatenate(rollouts):
    return jax.tree.map(lambda *xs: jnp.concatenate([x[:-1] for x in xs] + [xs[-1][-1:]], 0), *rollouts)


def dummy_rollout(config):
    t, b = config['rollout_length'] + 1, config['actor_streams']
    logits = jnp.zeros((t, b, 6), jnp.float32)
    return types.ActorRollout(observations={'observation': jnp.zeros((t, b, 10, 10, 4), jnp.float32)},
        actions=jnp.zeros((t, b), jnp.int32), rewards=jnp.zeros((t, b), jnp.float32),
        discounts=jnp.ones((t, b), bool), states={}, agent_outs={'logits': logits}, logits=logits)


def history_network(width, actions, *, lifetime_value=False):
    """Same causal LSTM as intrinsic.history_network, with an explicit tail mask.

The separate active mask handles an exact action-budget boundary without turning
a nonterminal native game transition into a fake episode termination.
"""
    def unroll(experience, memory, active):
        obs = flat_observations(experience.observations)
        encoded = jnp.tanh(hk.Linear(width, name='encode_observation')(obs))
        action = jax.nn.one_hot(experience.actions[:-1], actions)
        reward = experience.rewards[1:, :, None]
        terminal = (experience.discounts[1:, :, None] == 0).astype(encoded.dtype)
        features = jnp.concatenate((encoded[:-1], action, reward, terminal, encoded[1:]), -1)
        core = hk.LSTM(width)

        def step(state, item):
            transition, valid = item
            _, proposed = core(transition, state)
            state = jax.tree.map(lambda new, old: jnp.where(valid[:, None], new, old), proposed, state)
            return state, state.hidden

        memory_out, hiddens = hk.scan(step, memory, (features, active))
        if lifetime_value:
            history = jnp.concatenate((memory.hidden[None], hiddens), 0)
            values = hk.Linear(1, name='lifetime_value')(jnp.concatenate((history, encoded), -1))
            return values[..., 0], memory_out
        rewards = jnp.tanh(hk.Linear(1, name='intrinsic_reward')(hiddens)[..., 0])
        return jnp.where(active, rewards, 0.), memory_out
    return hk.without_apply_rng(hk.transform(unroll))


class RewardReplay(CompactReplay):
    """Raw external transitions, preceding context, and causal starting memories."""
    def __init__(self, capacity, seed, width):
        super().__init__(capacity, seed)
        self.memories = np.zeros((2, capacity, width), np.float32)

    def add_context(self, previous, current, memory):
        size = current.actions.shape[1]
        indices = (self.cursor + np.arange(size)) % self.capacity
        self.memories[:, indices] = np.stack(jax.device_get(memory))
        super().add(concatenate((previous, current)))

    def sample_context(self, batch):
        indices = self.rng.integers(self.size, size=batch)
        return self.sample_indices(indices)

    def sample_indices(self, indices):
        values = {k: np.swapaxes(v[indices], 0, 1) for k, v in self.data.items()}
        bits = np.unpackbits(values.pop('observation'), axis=-1, count=int(np.prod(self.observation_shape)))
        observations = bits.reshape(bits.shape[:2] + self.observation_shape).astype(np.float32)
        logits = values.pop('logits')
        rollout = types.ActorRollout(observations={'observation': observations},
            actions=values['actions'].astype(np.int32), rewards=values['rewards'],
            discounts=values['discounts'], agent_outs={'logits': logits}, states={}, logits=logits)
        memory = hk.LSTMState(hidden=self.memories[0, indices], cell=self.memories[1, indices])
        return rollout, memory


class State(NamedTuple):
    learner: object
    actor: object
    key: object
    reward_memory: object
    value_memory: object


class IntrinsicEngine:
    def __init__(self, agent, config):
        self.agent, self.config = agent, config
        self.width = config['hidden_size']
        self.reward = history_network(self.width, 6)
        self.lifetime = history_network(self.width, 6, lifetime_value=True)
        self.reward_opt = optax.chain(optax.clip_by_global_norm(config['outer_gradient_clip']),
                                     optax.adam(config['reward_learning_rate']))
        self.value_opt = optax.chain(optax.clip_by_global_norm(config['outer_gradient_clip']),
                                    optax.adam(config['lifetime_learning_rate']))
        self.eta = load_disco103()
        self.tail_actor = jax.jit(agent.actor_step)
        burn = config['replay_burn_in']

        @jax.jit
        def label(phi, rollout, memory, active):
            rewards, memory = self.reward.apply(phi, rollout, memory, active)
            return learning_rollout(rollout, rewards), memory
        self.label = label
        self.value_forward = jax.jit(self.lifetime.apply)

        def one(phi, learner, experience, memory, key):
            active = experience.discounts[:-1] > 0
            rewards, _ = self.reward.apply(phi, experience, memory, active)
            batch = jax.tree.map(lambda x: x[burn:], experience)
            batch = learning_rollout(batch, rewards[burn:])
            learner, _, logs = agent.learner_step(key, batch, learner, batch.first_state(time_axis=0),
                                                self.eta, is_meta_training=True)
            return learner, {k: logs[k] for k in ('global_update_norm', 'global_gradient_norm', 'total_loss', 'entropy')}
        self.one = jax.jit(one)

        def adapt(phi, learner, batches, memories, keys):
            def step(state, item):
                batch, memory, key = item
                new, _ = one(phi, state, batch, memory, key)
                return new, None
            learner, _ = jax.lax.scan(jax.checkpoint(step), learner, (batches, memories, keys))
            return learner.params, learner
        self.adapt = jax.jit(adapt)

        @jax.jit
        def outer_value(models, params, all_data, all_active,
                  query, query_active, value_memory, lifetime_ends):
            def value_loss(psi):
                values, memory = self.lifetime.apply(psi, all_data, value_memory, all_active)
                bootstrap = jnp.where(lifetime_ends, 0., values[-1])
                targets = bootstrapped_returns(all_data.rewards[1:], all_active,
                    jnp.ones_like(all_active), bootstrap, config['lifetime_discount'])
                advantages = jax.lax.stop_gradient(targets) - values[:-1]
                return .5 * masked_mean(advantages**2, all_active), (advantages[-query_active.shape[0]:], memory)

            (loss, (advantage, memory)), value_grad = jax.value_and_grad(value_loss, has_aux=True)(models.lifetime.params)

            def query_loss(theta):
                outputs, _ = agent.unroll_net(theta, query.first_state(time_axis=0), query)
                logp = jax.nn.log_softmax(outputs['logits'][:-1])
                chosen = jnp.take_along_axis(logp, query.actions[:-1, :, None], -1)[..., 0]
                return -masked_mean(chosen * jax.lax.stop_gradient(advantage), query_active)

            cotangent = jax.grad(query_loss)(params)
            value = apply_gradient(models.lifetime, value_grad, self.value_opt)
            logs = dict(lifetime_grad=optax.global_norm(value_grad),
                        lifetime_loss=loss, query_policy_loss=query_loss(params),
                        external=all_data.rewards[1:].sum(), query_external=query.rewards[1:].sum(),
                        physical_steps=all_active.sum(), query_steps=query_active.sum())
            return cotangent, value, memory, logs
        self.outer_value = outer_value

        @jax.jit
        def finish_reward(model, gradient):
            return apply_gradient(model, gradient, self.reward_opt), optax.global_norm(gradient)
        self.finish_reward = finish_reward
        self.add_gradients = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))

    def initialize(self, key, example):
        k1, k2 = jax.random.split(key)
        memory = zero_memory(example.actions.shape[1], self.width)
        active = example.discounts[:-1] > 0
        phi = self.reward.init(k1, example, memory, active)
        psi = self.lifetime.init(k2, example, memory, active)
        return IntrinsicModels(FrozenRule(self.eta), Trainable(phi, self.reward_opt.init(phi)),
                               Trainable(psi, self.value_opt.init(psi)))


def start_lifetime(config, index, engine):
    # Disjoint discovery, final-training, development and final-evaluation seeds.
    seeds = config['discovery_seed_start'] + 10000 * index
    env = AsterixBatch(range(seeds, seeds + config['actor_streams']))
    root = jax.random.fold_in(jax.random.PRNGKey(config['meta_seed']), index + 1)
    key, lkey, akey = jax.random.split(root, 3)
    learner = jax.jit(engine.agent.initial_learner_state)(lkey)
    memory = zero_memory(config['actor_streams'], config['hidden_size'])
    state = State(learner, engine.agent.initial_actor_state(akey), key, memory, memory)
    replay = RewardReplay(config['replay_capacity'], 510000 + index, config['hidden_size'])
    return dict(env=env, state=state, replay=replay, previous=None, previous_memory=memory,
                updates=0, collections=0, windows=0, warmup_steps=0, warmup_collections=0,
                query_backlog=0, query_steps=0,
                support_steps=0, initial_agent_digest=tree_digest(learner.params))


class LifetimeRunner:
    def __init__(self, engine, models, saved, *, audit=False):
        self.engine, self.models, self.saved = engine, models, saved
        self.audit = audit
        self.env = saved['env']
        self.state = jax.device_put(saved['state'])
        self.collect = collector(self.env, engine.agent, engine.config['rollout_length'])
        self.ts = jax.device_put(self.env.ts)

    def collect_chunk(self, *, remember=True):
        key, ckey = jax.random.split(self.state.key)
        actor, ts, raw = self.collect(self.state.learner.params, self.state.actor, self.ts, ckey)
        active = raw.discounts[:-1] > 0
        labelled, memory = self.engine.label(self.models.reward.params, raw, self.state.reward_memory, active)
        if remember:
            previous = self.saved['previous']
            if previous is None:
                previous = jax.tree.map(jnp.zeros_like, raw)
            self.saved['replay'].add_context(previous, raw, self.saved['previous_memory'])
            self.saved['previous'], self.saved['previous_memory'] = jax.device_get((raw, self.state.reward_memory))
        self.state = self.state._replace(key=key, actor=actor, reward_memory=memory)
        self.ts = ts
        self.saved['collections'] += 1
        return raw, active, labelled

    def warmup(self):
        before = self.env.steps
        collections = self.saved['collections']
        while self.saved['replay'].size < self.engine.config['replay_batch']:
            raw, active, _ = self.collect_chunk()
            _, memory = self.engine.value_forward(self.models.lifetime.params, raw, self.state.value_memory, active)
            self.state = self.state._replace(value_memory=memory)
        self.saved['warmup_steps'] += self.env.steps - before
        self.saved['warmup_collections'] += self.saved['collections'] - collections

    def finish_tail(self, target):
        """Exact physical actions, retaining native terminal flags and per-lane validity."""
        records, masks = [], []
        agent = self.engine.agent
        while self.env.steps < target:
            key, akey, bkey = jax.random.split(self.state.key, 3)
            before, actor = self.engine.tail_actor(self.state.learner.params, akey, self.ts, self.state.actor)
            before = before.replace(agent_outs={'logits': before.logits})
            physical = ~self.env.last.copy()
            active = physical & (np.cumsum(physical) <= target - self.env.steps)
            next_ts = jax.device_put(self.env.step(np.asarray(before.actions), target - self.env.steps))
            after, _ = self.engine.tail_actor(self.state.learner.params, bkey, next_ts, actor)
            after = after.replace(agent_outs={'logits': after.logits})
            pair = types.ActorRollout.from_timestep(jax.tree.map(lambda a, b: jnp.stack((a, b)), before, after))
            active = jnp.asarray(active)[None]
            _, memory = self.engine.label(self.models.reward.params, pair, self.state.reward_memory, active)
            self.state = self.state._replace(key=key, actor=actor, reward_memory=memory)
            self.ts = next_ts
            records.append(pair); masks.append(active)
        return records, masks

    def window(self, target):
        c = self.engine.config
        before = self.env.steps
        deferred = self.saved['query_backlog']
        maximum = (c['inner_steps'] - deferred + c['query_chunks']) * c['rollout_length'] * c['actor_streams']
        assert target - before >= maximum
        initial = self.state.learner
        support, support_masks, batches, memories, keys, pullbacks = [], [], [], [], [], []
        for inner in range(c['inner_steps']):
            if inner >= deferred:
                raw, active, labelled = self.collect_chunk()
                support.append(raw); support_masks.append(active)
            batch, memory = self.saved['replay'].sample_context(c['replay_batch'])
            key, lkey = jax.random.split(self.state.key)
            # Cache the VJP of the actual update before collecting with its policy.
            # There is no separately reconstructed policy or trajectory of updates.
            learner, pullback, agent_logs = jax.vjp(
                lambda phi, state: self.engine.one(phi, state, batch, memory, lkey),
                self.models.reward.params, self.state.learner, has_aux=True)
            pullbacks.append(pullback)
            self.state = self.state._replace(key=key, learner=learner)
            batches.append(batch); memories.append(memory); keys.append(lkey)
            self.saved['updates'] += 1
        query_start = self.env.steps
        query, query_masks = [], []
        for _ in range(c['query_chunks']):
            raw, active, _ = self.collect_chunk()
            query.append(raw); query_masks.append(active)
        next_maximum = c['inner_steps'] * c['rollout_length'] * c['actor_streams']
        if target - self.env.steps < next_maximum:
            tail, masks = self.finish_tail(target)
            query.extend(tail); query_masks.extend(masks)
        all_data = concatenate(support + query)
        all_active = jnp.concatenate(support_masks + query_masks)
        query_data = concatenate(query)
        query_active = jnp.concatenate(query_masks)
        policy_cotangent, value, value_memory, logs = self.engine.outer_value(
            self.models, self.state.learner.params,
            all_data, all_active, query_data, query_active, self.state.value_memory, self.env.steps == target)
        def zero_cotangent(x):
            if jnp.issubdtype(x.dtype, jnp.inexact): return jnp.zeros_like(x)
            return np.zeros(x.shape, dtype=jax.dtypes.float0)
        cotangent = jax.tree.map(zero_cotangent, self.state.learner).replace(params=policy_cotangent)
        reward_grad = jax.tree.map(jnp.zeros_like, self.models.reward.params)
        for pullback in reversed(pullbacks):
            gradient, cotangent = pullback(cotangent)
            reward_grad = self.engine.add_gradients(reward_grad, gradient)
        reward, reward_norm = self.engine.finish_reward(self.models.reward, reward_grad)
        updated = IntrinsicModels(self.models.rule, reward, value)
        logs['reward_grad'] = reward_norm
        if self.audit:
            stacked = lambda xs: jax.tree.map(lambda *ys: jnp.stack(ys), *xs)
            batches, memories, keys = stacked(batches), stacked(memories), jnp.stack(keys)
            self.last_window = (initial, batches, memories, keys)
            self.last_reward_gradient = reward_grad
            self.last_query_policy_digest = tree_digest(self.state.learner.params)
        self.models = updated
        self.state = self.state._replace(value_memory=value_memory)
        logs = {k: float(v) for k, v in jax.device_get(logs | agent_logs).items()}
        rewards = np.asarray(labelled.rewards[1:])
        valid = np.asarray(support_masks[-1])
        logs.update(intrinsic_mean=float(rewards[valid].mean()),
                    intrinsic_std=float(rewards[valid].std()),
                    intrinsic_saturated_fraction=float((np.abs(rewards[valid]) > .99).mean()))
        assert all(np.isfinite(v) for v in logs.values()), logs
        assert logs['physical_steps'] == self.env.steps - before
        assert logs['query_steps'] == self.env.steps - query_start
        self.saved['windows'] += 1
        self.saved['query_backlog'] = c['query_chunks']
        self.saved['support_steps'] += query_start - before
        self.saved['query_steps'] += self.env.steps - query_start
        return logs

    def snapshot(self):
        jax.effects_barrier()
        self.saved['state'] = jax.device_get(self.state)
        return self.saved
