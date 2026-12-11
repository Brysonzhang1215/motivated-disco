"""JAX DoorKey-5x5 dynamics, checked against pinned Farama MiniGrid.

Uses the native seven actions, uniform procedural start distribution and reward.
The observation is a lossless one-hot encoding of FullyObsWrapper's image.
The mission is constant; orientation is already encoded in the agent cell.
"""
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs
from disco_rl import types


ENV_ID = "MiniGrid-DoorKey-5x5-v0"
MAX_STEPS = 250
# Farama samples door y from [1, height-2), excluding the bottom interior row.
STARTS = np.array([(door, agent, key, direction)
                  for door, agent, key, direction in product(range(1, 3), range(1, 4),
                                                            range(1, 4), range(4))
                  if agent != key], dtype=np.int32)
DIRECTIONS = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]], jnp.int32)


class State(NamedTuple):
    rng: jax.Array
    pos: jax.Array
    direction: jax.Array
    key_pos: jax.Array
    door_y: jax.Array
    door_state: jax.Array  # 0 open, 1 closed, 2 locked
    t: jax.Array
    last: jax.Array
    steps: jax.Array
    episodes: jax.Array
    solves: jax.Array
    returns: jax.Array
    picked: jax.Array
    unlocked: jax.Array


def raw_image(s):
    x, y = jnp.meshgrid(jnp.arange(5), jnp.arange(5), indexing="ij")
    wall = (x == 0) | (x == 4) | (y == 0) | (y == 4) | (x == 2)
    image = jnp.stack([jnp.where(wall, 2, 1), jnp.where(wall, 5, 0),
                       jnp.zeros((5, 5), jnp.int32)], -1)
    image = image.at[3, 3].set(jnp.array([8, 1, 0]))
    image = image.at[2, s.door_y].set(jnp.array([4, 4, s.door_state]))
    image = jax.lax.cond(s.key_pos[0] >= 0,
        lambda a: a.at[s.key_pos[0], s.key_pos[1]].set(jnp.array([5, 4, 0])),
        lambda a: a, image)
    return image.at[s.pos[0], s.pos[1]].set(jnp.array([10, 0, s.direction]))


def observation(s):
    image = raw_image(s)
    return jnp.concatenate([jax.nn.one_hot(image[..., 0], 11),
                            jax.nn.one_hot(image[..., 1], 6),
                            jax.nn.one_hot(image[..., 2], 4)], -1).astype(jnp.float32)


class DoorKey:
    def __init__(self, batch_size, eval_mode=False):
        self.batch_size = batch_size
        self.eval_mode = eval_mode

    def single_observation_spec(self):
        return {"observation": specs.Array((5, 5, 21), np.float32)}

    def single_action_spec(self):
        return specs.BoundedArray((), np.int32, 0, 6)

    def initial(self, rng, start_id):
        door, agent, key, direction = jnp.asarray(STARTS)[start_id]
        z = jnp.int32(0)
        return State(rng, jnp.array([1, agent]), direction, jnp.array([1, key]),
                     door, jnp.int32(2), z, jnp.bool_(False), z, z, z,
                     jnp.float32(0), jnp.bool_(False), jnp.bool_(False))

    def timestep(self, s, reward, kind):
        return types.EnvironmentTimestep(observation={"observation": observation(s)},
            reward=jnp.asarray(reward, jnp.float32), step_type=jnp.asarray(kind, jnp.int32))

    def _reset(self, rng):
        rng, key = jax.random.split(rng)
        s = self.initial(rng, jax.random.randint(key, (), 0, len(STARTS)))
        return s, self.timestep(s, 0., 0)

    def reset(self, rng):
        return jax.vmap(self._reset)(jax.random.split(rng, self.batch_size))

    def reset_ids(self, rng, ids):
        s = jax.vmap(self.initial)(jax.random.split(rng, self.batch_size), ids)
        return s, jax.vmap(self.timestep)(s, jnp.zeros(self.batch_size), jnp.zeros(self.batch_size, jnp.int32))

    def move(self, s, action):
        front = s.pos + DIRECTIONS[s.direction]
        is_door = (front[0] == 2) & (front[1] == s.door_y)
        wall = ((front <= 0) | (front >= 4)).any() | ((front[0] == 2) & ~is_door)
        is_key = jnp.all(front == s.key_pos)
        is_goal = jnp.all(front == jnp.array([3, 3]))
        carrying = s.key_pos[0] < 0
        forward = (action == 2) & ~wall & ~is_key & (~is_door | (s.door_state == 0))
        pickup = (action == 3) & is_key & ~carrying
        drop = (action == 4) & carrying & ~wall & ~is_door & ~is_goal
        toggle = (action == 5) & is_door & ((s.door_state != 2) | carrying)
        door_state = jnp.where(toggle, jnp.where(s.door_state == 0, 1, 0), s.door_state)
        key_pos = jnp.where(pickup, jnp.array([-1, -1]), jnp.where(drop, front, s.key_pos))
        direction = (s.direction + jnp.where(action == 0, -1, jnp.where(action == 1, 1, 0))) % 4
        t = s.t + 1
        success = forward & is_goal
        last = success | (t >= MAX_STEPS)
        reward = jnp.where(success, 1. - .9 * (t.astype(jnp.float32) / MAX_STEPS), 0.)
        new = s._replace(pos=jnp.where(forward, front, s.pos), direction=direction,
            key_pos=key_pos, door_state=door_state, t=t, last=last,
            steps=s.steps+1, episodes=s.episodes+last.astype(jnp.int32),
            solves=s.solves+success.astype(jnp.int32), returns=s.returns+reward,
            picked=s.picked | pickup, unlocked=s.unlocked | (door_state != 2))
        return new, self.timestep(new, reward, jnp.where(last, 2, 1))

    def _step(self, s, action):
        def reset(old):
            if self.eval_mode:
                return old, self.timestep(old, 0., 2)
            new, _ = self._reset(old.rng)
            new = new._replace(steps=old.steps, episodes=old.episodes,
                               solves=old.solves, returns=old.returns)
            return new, self.timestep(new, 0., 0)
        # Explicit, nonphysical reset transition; official learner masks LAST actions.
        return jax.lax.cond(s.last, reset, lambda old: self.move(old, action), s)

    def step(self, state, actions):
        return jax.vmap(self._step)(state, actions)
