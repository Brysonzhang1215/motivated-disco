"""Host collector for native Crafter. A LAST-to-FIRST slot never steps the game."""
from typing import NamedTuple

import crafter
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types


class Record(NamedTuple):
    frame: np.ndarray
    action: int
    reward: float
    continuation: bool
    logits: np.ndarray


def actor_fn(agent):
    @jax.jit
    def logits(params, pixels):
        obs = {'observation': pixels.astype(jnp.float32) / 255.}
        return agent._network.one_step(params, {}, obs, None)[0]['logits']
    return logits


def collect(worlds, predict, params, rng, *, slots=None, physical=None):
    """Each stream has an exact slot count or its own physical action target."""
    if (slots is None) == (physical is None):
        raise ValueError('Specify slots or physical counts')
    start = np.array([w.moves for w in worlds])
    target = start + np.asarray(physical) if physical is not None else None
    rows = [[] for w in worlds]
    finished = np.zeros(len(worlds), bool)
    while not finished.all():
        logits = np.asarray(predict(params, np.stack([w.frame for w in worlds])))
        if not np.isfinite(logits).all():
            raise FloatingPointError('Nonfinite actor logits')
        # Gumbel-max samples exactly from the softmax behaviour policy.
        actions = np.argmax(logits + rng.gumbel(size=logits.shape), axis=-1)
        for i, w in enumerate(worlds):
            if finished[i]:
                continue
            at_end = w.moves == target[i] if target is not None else len(rows[i]) == slots
            rows[i].append(Record(w.frame, int(actions[i]), float(w.reward),
                                  not w.last, logits[i].copy()))
            if at_end:
                finished[i] = True
            else:
                w.send_action(actions[i])
        for i, w in enumerate(worlds):
            if not finished[i]:
                w.receive()
    if target is not None:
        np.testing.assert_array_equal([w.moves for w in worlds], target)
    for i, lane in enumerate(rows):
        assert sum(r.continuation for r in lane[:-1]) == worlds[i].moves - start[i]
    return rows


def pack(lanes, multiple=1):
    """Left padding has no action and never advances history or contributes a loss."""
    steps = max(len(lane)-1 for lane in lanes)
    steps = ((steps + multiple-1)//multiple)*multiple
    shape = (steps+1, len(lanes))
    pixels = np.zeros((*shape, 64, 64, 12), np.uint8)
    actions = np.zeros(shape, np.int32)
    rewards = np.zeros(shape, np.float32)
    discounts = np.zeros(shape, bool)
    logits = np.zeros((*shape, 17), np.float32)
    for i, lane in enumerate(lanes):
        dest = (slice(-len(lane), None), i)
        pixels[dest] = np.stack([r.frame for r in lane])
        actions[dest] = [r.action for r in lane]
        rewards[dest] = [r.reward for r in lane]
        discounts[dest] = [r.continuation for r in lane]
        logits[dest] = np.stack([r.logits for r in lane])
    return types.ActorRollout(observations={'observation': pixels}, actions=actions,
                              rewards=rewards, discounts=discounts, states={},
                              logits=logits, agent_outs={'logits':logits})


def normalized(raw):
    pixels = raw.observations['observation'].astype(jnp.float32) / 255.
    return raw.replace(observations={'observation':pixels})


def score(episodes):
    if not episodes:
        raise ValueError('Scoring requires a completed episode')
    names = sorted(crafter.constants.achievements)
    if len(names) != 22 or any(set(e['achievements']) != set(names) for e in episodes):
        raise ValueError('Incomplete native achievement vector')
    rates = {name:100.*np.mean([e['achievements'][name] > 0 for e in episodes])
             for name in names}
    return dict(episodes=len(episodes), score=float(np.expm1(np.mean(np.log1p(list(rates.values()))))),
                native_return=float(np.mean([e['native_return'] for e in episodes])),
                achievement_percent=rates)
