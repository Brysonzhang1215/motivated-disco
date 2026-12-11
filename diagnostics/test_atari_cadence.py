"""Cadence event counts and exact emulator/replay continuation checks."""
import pickle

import jax
import numpy as np
import pytest
from disco_rl import types
from disco_experiments.release_train import Replay
from diagnostics.atari_cadence import (expected_updates,snapshot_env,restore_env,
    snapshot_replay,restore_replay)
from diagnostics.atari_env import AtariBatch


def rollout(actors,value=0):
    t=29
    observation=np.arange(t*actors*4,dtype=np.float32).reshape(t,actors,4)/255+value
    logits=np.arange(t*actors*6,dtype=np.float32).reshape(t,actors,6)/100
    return types.ActorRollout(observations={'observation':observation},
        actions=np.full((t,actors),value%6,np.int32),rewards=np.full((t,actors),value,np.float32),
        discounts=np.ones((t,actors),bool),agent_outs={'logits':logits},states={},logits=logits)


@pytest.mark.parametrize('actors,collections,expected',[(2,32,1),(8,8,1),(2,128,97),(8,32,25)])
def test_updates_follow_actual_replay_occupancy(actors,collections,expected):
    replay=Replay(1024,99);updates=0
    for call in range(collections):
        replay.add(rollout(actors,call))
        if replay.size>=64:
            batch=replay.sample(64);assert batch.actions.shape==(29,64)
            updates+=1
    assert updates==expected
    assert updates==expected_updates(collections,actors)
    # 128 two-actor and32 eight-actor collections both acquire7168 slots;
    # the former performs97 updates, the latter25, after warmup.
    assert collections*actors*28 in (1792,7168)


@pytest.mark.parametrize('fills',[1,5])
def test_replay_pickle_preserves_sampler_ring_and_nonbinary_observations(fills):
    replay=Replay(8,971)
    for call in range(fills):replay.add(rollout(2,call))
    snapshot=snapshot_replay(replay)
    assert snapshot['data'].rewards.shape[0]==replay.size
    restored=restore_replay(pickle.loads(pickle.dumps(snapshot)))
    assert (restored.size,restored.cursor,restored.capacity)==(replay.size,replay.cursor,replay.capacity)
    for _ in range(3):
        original=replay.sample(64);copy=restored.sample(64)
        for a,b in zip(jax.tree.leaves(original),jax.tree.leaves(copy)):np.testing.assert_array_equal(a,b)
    replay.add(rollout(2,17));restored.add(rollout(2,17))
    for a,b in zip(jax.tree.leaves(replay.sample(64)),jax.tree.leaves(restored.sample(64))):np.testing.assert_array_equal(a,b)


def test_real_ale_system_rng_adapter_and_post_terminal_resets_restore_exactly():
    pytest.importorskip('ale_py');pytest.importorskip('gymnasium')
    original=AtariBatch(batch_size=2,seeds=[891,892],episode_cap=17)
    restored=AtariBatch(batch_size=2,seeds=[989,990],episode_cap=17)
    rng=np.random.default_rng(911)
    try:
        for _ in range(11):original.step(rng.integers(6,size=2,dtype=np.int32))
        state=pickle.loads(pickle.dumps(snapshot_env(original)))
        restore_env(restored,state)
        # The continuation crosses multiple capped LAST and dummy FIRST
        # transitions. Sticky-action RNG must also be restored by SystemState.
        for _ in range(53):
            actions=rng.integers(6,size=2,dtype=np.int32)
            a=original.step(actions);b=restored.step(actions)
            for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):np.testing.assert_array_equal(x,y)
            assert original.steps==restored.steps and original.frames==restored.frames
            for name in ('stacked','last','episodes','running_return','running_length','completed_return','completed_frames'):
                np.testing.assert_array_equal(getattr(original,name),getattr(restored,name))
            assert original.finished_episodes==restored.finished_episodes
    finally:original.close();restored.close()
