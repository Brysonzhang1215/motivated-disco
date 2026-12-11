"""Replay provenance and sampling tests, independent of the Disco update rule."""
import copy

import jax
import numpy as np
import pytest

from disco_rl import types
from disco_experiments.compact_replay import CompactReplay
from diagnostics.replay_sampling import TaggedReplay, choose_batch, merge_rollouts


def rollout(ids, length=29):
    ids = np.asarray(ids, dtype=np.int64)
    t = np.arange(length, dtype=np.int64)[:, None]
    bits = ((ids[:, None] >> np.arange(8)) & 1).astype(np.float32)
    observations = np.broadcast_to(bits[None], (length, len(ids), 8)).copy().reshape(length, len(ids), 2, 2, 2)
    actions = ((ids[None] + t) % 4).astype(np.int32)
    rewards = (ids[None] + t * 1000).astype(np.float32)
    logits = np.broadcast_to(ids[None, :, None] / 100 + np.arange(4)[None, None], (length, len(ids), 4)).astype(np.float32).copy()
    return types.ActorRollout(
        observations={"observation": observations}, actions=actions,
        rewards=rewards, discounts=np.ones((length, len(ids)), dtype=bool),
        agent_outs={"logits": logits, "unused_head": np.zeros((length, len(ids), 3), np.float32)},
        states={}, logits=logits,
    )


def assert_identical(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert np.asarray(x).dtype == np.asarray(y).dtype
        np.testing.assert_array_equal(x, y)


def assert_tags_match_data(batch, metadata):
    np.testing.assert_array_equal(batch.rewards[0], metadata["trajectory_ids"])
    assert metadata["policy_versions"].dtype == np.int64
    assert metadata["trajectory_ids"].dtype == np.int64


def test_tagged_sampler_is_bit_identical_to_original_with_same_rng():
    original = CompactReplay(64, 17)
    tagged = TaggedReplay(64, 17)
    for group in range(12):
        ids = np.arange(8 * group, 8 * group + 8)
        current = rollout(ids)
        original.add(current)
        tagged.add(current, group, ids)
        for size in [1, 64, 129]:
            expected = original.sample(size)
            actual, metadata = tagged.sample_with_metadata(size)
            assert_identical(actual, expected)
            assert_tags_match_data(actual, metadata)
            np.testing.assert_array_equal(metadata["policy_versions"], metadata["trajectory_ids"] // 8)
        assert original.rng.bit_generator.state == tagged.rng.bit_generator.state


def test_baseline_choose_batch_matches_existing_insert_then_sample():
    original = CompactReplay(128, 81)
    tagged = TaggedReplay(128, 81)
    fresh_rng = np.random.default_rng(93)
    untouched_state = copy.deepcopy(fresh_rng.bit_generator.state)
    for group in range(16):
        ids = np.arange(8 * group, 8 * group + 8)
        current = rollout(ids)
        original.add(current)
        actual, metadata = choose_batch(tagged, current, group, ids, 0, fresh_rng)
        if original.size < 64:
            assert actual is metadata is None
        else:
            assert_identical(actual, original.sample(64))
            assert_tags_match_data(actual, metadata)
            assert not metadata["forced_fresh"].any()
        assert tagged.rng.bit_generator.state == original.rng.bit_generator.state
    assert fresh_rng.bit_generator.state == untouched_state


@pytest.mark.parametrize("nfresh", [2, 8])
def test_forced_fresh_entries_are_distinct_current_policy_and_old_excludes_current(nfresh):
    replay = TaggedReplay(64, 10)
    rng = np.random.default_rng(92)
    for group in range(7):
        ids = np.arange(group * 8, group * 8 + 8)
        batch, _ = choose_batch(replay, rollout(ids), group, ids, nfresh, rng)
        assert batch is None
    ids = np.arange(56, 64)
    current = rollout(ids)
    batch, metadata = choose_batch(replay, current, 7, ids, nfresh, rng)
    assert batch.rewards.shape == (29, 64)
    assert_tags_match_data(batch, metadata)
    assert set(batch.agent_outs) == {"logits"}
    fresh_ids = metadata["trajectory_ids"][:nfresh]
    assert len(np.unique(fresh_ids)) == nfresh
    assert set(fresh_ids).issubset(set(ids))
    np.testing.assert_array_equal(metadata["policy_versions"][:nfresh], np.full(nfresh, 7))
    assert not np.isin(metadata["trajectory_ids"][nfresh:], ids).any()
    np.testing.assert_array_equal(metadata["forced_fresh"], np.arange(64) < nfresh)
    np.testing.assert_array_equal(metadata["is_current_group"], metadata["forced_fresh"])
    np.testing.assert_array_equal(fresh_ids, ids[metadata["fresh_source_indices"]])
    assert replay.size == replay.capacity == 64
    assert set(replay.trajectory_ids) == set(range(64))


def test_fifo_eviction_keeps_tags_and_data_aligned():
    replay = TaggedReplay(20, 10)
    for group in range(3):
        ids = np.arange(group * 8, group * 8 + 8)
        replay.add(rollout(ids), group, ids)
    assert replay.size == 20 and replay.cursor == 4
    assert set(replay.trajectory_ids) == set(range(4, 24))
    batch, metadata = replay.sample_with_metadata(600)
    assert_tags_match_data(batch, metadata)
    assert np.all((metadata["trajectory_ids"] >= 4) & (metadata["trajectory_ids"] < 24))
    np.testing.assert_array_equal(metadata["policy_versions"], metadata["trajectory_ids"] // 8)


def test_warmup_and_all_collected_insertions_are_identical_across_arms():
    replays = [TaggedReplay(128, 10) for _ in range(3)]
    rngs = [np.random.default_rng(40) for _ in range(3)]
    for group in range(10):
        ids = np.arange(group * 8, group * 8 + 8)
        results = [choose_batch(r, rollout(ids), group, ids, n, g) for r, n, g in zip(replays, [0, 2, 8], rngs)]
        assert all((b is None) == (group < 7) for b, _ in results)
        assert all(r.size == min(128, (group + 1) * 8) for r in replays)
        for replay in replays[1:]:
            np.testing.assert_array_equal(replay.trajectory_ids, replays[0].trajectory_ids)
            np.testing.assert_array_equal(replay.policy_versions, replays[0].policy_versions)
            for name in replay.data:
                np.testing.assert_array_equal(replay.data[name][:replay.size], replays[0].data[name][:replay.size])


def test_merge_preserves_four_full_windows_and_chronological_group_order():
    groups = [rollout(np.arange(i * 2, i * 2 + 2)) for i in range(4)]
    merged = merge_rollouts(groups)
    assert merged.rewards.shape == (29, 8)
    np.testing.assert_array_equal(merged.rewards[0], np.arange(8))
    for group_index, group in enumerate(groups):
        reconstructed = jax.tree.map(lambda x: x[:, 2 * group_index:2 * group_index + 2], merged)
        assert_identical(reconstructed, group)


def test_invalid_fresh_group_or_reinsertion_fails_explicitly():
    replay = TaggedReplay(64, 10)
    ids = np.arange(8)
    with pytest.raises(ValueError, match="more than one policy"):
        choose_batch(replay, rollout(ids), np.arange(8), ids, 2, np.random.default_rng(0))
    with pytest.raises(ValueError, match="exceeds"):
        choose_batch(replay, rollout(ids), 0, ids, 9, np.random.default_rng(0))
    with pytest.raises(ValueError, match="distinct ID"):
        replay.add(rollout(ids), 0, np.zeros(8, dtype=np.int64))
    replay.add(rollout(ids), 0, ids)
    with pytest.raises(ValueError, match="already inserted"):
        choose_batch(replay, rollout(ids), 0, ids, 2, np.random.default_rng(0))
