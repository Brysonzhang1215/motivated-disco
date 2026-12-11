"""Batched native MinAtar Asterix; game dynamics and NumPy RNG are upstream."""
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs
from jax.experimental import io_callback
from minatar import Environment
from disco_rl import types


class AsterixBatch:
    def __init__(self, seeds, eval_mode=False):
        self.seeds = list(map(int, seeds))
        self.batch_size = len(self.seeds)
        self.eval_mode = eval_mode
        self.games = []
        for seed in self.seeds:
            game = Environment('asterix', sticky_action_prob=0.1, difficulty_ramping=True)
            game.seed(seed)
            game.reset()
            self.games.append(game)
        self.last = np.zeros(self.batch_size, bool)
        self.steps = 0
        self.episodes = np.zeros(self.batch_size, np.int64)
        self.scores = np.zeros(self.batch_size, np.float32)
        self.lengths = np.zeros(self.batch_size, np.int64)
        self.total_reward = 0.
        self.recent_scores = deque(maxlen=100)
        self.ts = self.timestep(np.zeros(self.batch_size, np.float32),
                                np.zeros(self.batch_size, np.int32))

    def single_observation_spec(self):
        assert self.games[0].state_shape() == [10, 10, 4]
        return {'observation': specs.Array((10, 10, 4), np.float32)}

    def single_action_spec(self):
        assert self.games[0].num_actions() == 6
        return specs.BoundedArray((), np.int32, 0, 5)

    def timestep(self, rewards, kinds):
        return types.EnvironmentTimestep(
            observation={'observation': np.stack([g.state() for g in self.games]).astype(np.float32)},
            reward=np.asarray(rewards, np.float32), step_type=np.asarray(kinds, np.int32))

    def step(self, actions, physical_limit=None):
        actions = np.asarray(actions, np.int32)
        assert actions.shape == (self.batch_size,) and np.all((actions >= 0) & (actions < 6))
        rewards = np.zeros(self.batch_size, np.float32)
        kinds = np.array(self.ts.step_type, copy=True)
        remaining = self.batch_size if physical_limit is None else int(physical_limit)
        for i, (game, action) in enumerate(zip(self.games, actions, strict=True)):
            if self.last[i]:
                if self.eval_mode:
                    kinds[i] = 2
                else:
                    # A LAST-to-FIRST slot resets, but is not a game action.
                    # Native reset deliberately preserves the wrapper's last_action.
                    game.reset()
                    self.last[i] = False
                    self.scores[i] = 0
                    self.lengths[i] = 0
                    kinds[i] = 0
                continue
            if remaining <= 0:
                continue
            reward, done = game.act(int(action))
            remaining -= 1
            self.steps += 1
            self.scores[i] += reward
            self.lengths[i] += 1
            self.total_reward += reward
            rewards[i] = reward
            kinds[i] = 2 if done else 1
            self.last[i] = done
            if done:
                self.episodes[i] += 1
                self.recent_scores.append(float(self.scores[i]))
        self.ts = self.timestep(rewards, kinds)
        return self.ts


def collector(env, agent, length):
    """Ordered host callbacks keep native dynamics inside the compiled rollout."""
    signature = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), env.ts)

    @jax.jit
    def collect(params, actor, ts, key):
        keys = jax.random.split(key, length + 1)

        def step(carry, rng):
            actor, ts = carry
            ats, actor = agent.actor_step(params, rng, ts, actor)
            ats = ats.replace(agent_outs={'logits': ats.logits})
            ts = io_callback(env.step, signature, ats.actions, ordered=True)
            return (actor, ts), ats

        (actor, ts), ats = jax.lax.scan(step, (actor, ts), keys[:-1])
        bootstrap, _ = agent.actor_step(params, keys[-1], ts, actor)
        bootstrap = bootstrap.replace(agent_outs={'logits': bootstrap.logits})
        records = jax.tree.map(lambda x, y: jnp.concatenate([x, y[None]], 0), ats, bootstrap)
        return actor, ts, types.ActorRollout.from_timestep(records)

    return collect
