"""Jittable reconstructions of Zheng et al. (ICML 2020), Fig. 2 and App. B.

No original environment source is supplied by the DiscoRL repository. The map
is transcribed from Fig. 2a. ABC objects are resampled without replacement at
EVERY episode (Fig. 2 caption), excluding the fixed central agent spawn.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs
from disco_rl import types
from disco_rl.environments.base import Environment

MOVES = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=jnp.int32)


def empty_rooms_map():
    walls = np.zeros((13, 13), dtype=bool)
    walls[[0, -1], :] = True
    walls[:, [0, -1]] = True
    walls[6, :] = True
    walls[:, 6] = True
    walls[3, 6] = walls[9, 6] = False
    walls[6, 3] = walls[6, 9] = False
    return walls


class State(NamedTuple):
    rng: jax.Array
    pos: jax.Array
    goal: jax.Array
    objects: jax.Array
    values: jax.Array
    terminal: jax.Array
    episode: jax.Array
    t: jax.Array
    steps: jax.Array
    ep_return: jax.Array
    returns: jax.Array
    lengths: jax.Array
    choices: jax.Array
    visited: jax.Array


class Gridworld(Environment):
    """A batch of one task; vmap OUTSIDE Agent for independent policy lifetimes.

    dm_env-style explicit reset transition: LAST shows the terminal frame; the
    next step ignores the action and resets the episode. Official Agent masks
    that transition. It consumes no physical step, reward, or episode budget.
    """
    batch_size = 1

    def __init__(self, name, episodes=None):
        if name not in ("empty_rooms", "random_abc"):
            raise ValueError(name)
        self.name = name
        self.episodes = episodes or (200 if name == "empty_rooms" else 50)
        self.time_limit = 100 if name == "empty_rooms" else 10
        self.size = 13 if name == "empty_rooms" else 5
        self.start = jnp.array([3, 3] if name == "empty_rooms" else [2, 2], jnp.int32)
        self.walls = jnp.array(empty_rooms_map() if name == "empty_rooms" else np.zeros((5, 5), bool))
        self.free = jnp.array(np.argwhere(~np.array(self.walls)), jnp.int32)
        self.object_cells = jnp.array([i for i in range(25) if i != 12], jnp.int32)

    def single_action_spec(self):
        return specs.BoundedArray((), np.int32, 0, 3)

    def single_observation_spec(self):
        return {"observation": specs.Array((self.size, self.size, 5), np.float32)}

    def _objects(self, key):
        cells = jax.random.permutation(key, self.object_cells)[:3]
        return jnp.stack([cells // 5, cells % 5], axis=-1)

    def observation(self, s):
        # Wall / agent / A / B / C channels. Hidden goals and object VALUES
        # never enter observations. No timestep or task ID is exposed.
        obs = jnp.zeros((self.size, self.size, 5), jnp.float32)
        obs = obs.at[:, :, 0].set(self.walls)
        obs = obs.at[s.pos[0], s.pos[1], 1].set(1.)
        if self.name == "random_abc":
            obs = obs.at[s.objects[:, 0], s.objects[:, 1], jnp.arange(2, 5)].set(1.)
        return obs

    def _timestep(self, s, reward, first=False):
        step_type = jnp.where(s.terminal, 2, jnp.where(first, 0, 1)).astype(jnp.int32)
        return types.EnvironmentTimestep(
            observation={"observation": self.observation(s)[None]},
            reward=jnp.asarray(reward, jnp.float32)[None], step_type=step_type[None])

    def reset(self, rng_key):
        key, goal_key, obj_key, value_key = jax.random.split(rng_key, 4)
        u = jax.random.uniform(value_key, (3,))
        values = jnp.array([-1., -.5, 0.]) + u * jnp.array([2., .5, .5])
        s = State(key, self.start, self.free[jax.random.randint(goal_key, (), 0, len(self.free))],
                  self._objects(jax.random.fold_in(key, 0)), values, jnp.array(False), jnp.array(0),
                  jnp.array(0), jnp.array(0), jnp.array(0., jnp.float32),
                  jnp.zeros(self.episodes), jnp.zeros(self.episodes, jnp.int32),
                  jnp.full(self.episodes, -1, jnp.int32),
                  jnp.zeros((self.size, self.size), bool).at[tuple(self.start)].set(True))
        return s, self._timestep(s, 0., first=True)

    def step(self, s, actions):
        def advance(s):
            # Layout stream depends on episode ID, never episode duration.
            # Algorithms receive identical per-episode layouts for paired tasks.
            key = s.rng
            obj_key = jax.random.fold_in(key, s.episode)
            def reset_episode(s):
                ns = s._replace(rng=key, pos=self.start, terminal=jnp.array(False),
                                t=jnp.array(0), ep_return=jnp.array(0., jnp.float32),
                                objects=self._objects(obj_key) if self.name == "random_abc" else s.objects)
                return ns, self._timestep(ns, 0., first=True)

            def move(s):
                proposed = jnp.clip(s.pos + MOVES[actions[0]], 0, self.size - 1)
                pos = jnp.where(self.walls[tuple(proposed)], s.pos, proposed)
                if self.name == "empty_rooms":
                    hit = jnp.all(pos == s.goal)
                    reward = hit.astype(jnp.float32)
                    choice = jnp.where(hit, 0, -1)
                else:
                    hits = jnp.all(s.objects == pos, axis=-1)
                    hit = jnp.any(hits)
                    reward = jnp.sum(hits * s.values)
                    choice = jnp.where(hit, jnp.argmax(hits), -1)
                t = s.t + 1
                terminal = hit | (t >= self.time_limit)
                ret = s.ep_return + reward
                # The final episode increments episode to the lifetime limit.
                # Completed lifetimes are absorbing; no task can be resampled.
                ns = s._replace(
                    rng=key, pos=pos, terminal=terminal, t=t, steps=s.steps + 1,
                    ep_return=ret, episode=s.episode + terminal.astype(jnp.int32),
                    returns=s.returns.at[s.episode].set(jnp.where(terminal, ret, s.returns[s.episode])),
                    lengths=s.lengths.at[s.episode].set(jnp.where(terminal, t, s.lengths[s.episode])),
                    choices=s.choices.at[s.episode].set(jnp.where(terminal, choice, s.choices[s.episode])),
                    visited=s.visited.at[tuple(pos)].set(True))
                return ns, self._timestep(ns, reward)
            return jax.lax.cond(s.terminal, reset_episode, move, s)

        return jax.lax.cond(s.episode >= self.episodes,
                            lambda s: (s, self._timestep(s, 0.)), advance, s)
