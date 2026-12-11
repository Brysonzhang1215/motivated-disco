"""Tagged, lossless replay selection for a controlled data-freshness study.

The original CompactReplay remains unmodified. Policy versions and trajectory
IDs are host-side diagnostics; they are never inputs to the Disco learner.
"""
import copy

import jax
import numpy as np

from disco_experiments.compact_replay import CompactReplay

BATCH_SIZE = 64


def _integer_vector(value, length, name, *, broadcast=False):
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integers")
    if broadcast and array.ndim == 0:
        array = np.full(length, array, dtype=np.int64)
    if array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    return array.astype(np.int64, copy=False)


def _group_metadata(rollout, version, ids):
    if len(rollout.rewards.shape) != 2:
        raise ValueError("Expected time-major rollout rewards [T+1, B]")
    count = rollout.rewards.shape[1]
    versions = _integer_vector(version, count, "policy versions", broadcast=True)
    trajectory_ids = _integer_vector(ids, count, "trajectory IDs")
    if np.unique(trajectory_ids).size != count:
        raise ValueError("Each collected trajectory needs a distinct ID")
    return versions, trajectory_ids


class TaggedReplay(CompactReplay):
    """Original FIFO/sampler plus provenance arrays sharing its ring indices."""

    def __init__(self, capacity, seed):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        super().__init__(capacity, seed)
        self.policy_versions = np.full(capacity, -1, dtype=np.int64)
        self.trajectory_ids = np.full(capacity, -1, dtype=np.int64)
        self._seen_ids = set()

    def add(self, rollout, version, ids):
        versions, trajectory_ids = _group_metadata(rollout, version, ids)
        if any(int(i) in self._seen_ids for i in trajectory_ids):
            raise ValueError("Trajectory IDs must be unique across collections")
        count = trajectory_ids.size
        indices = (self.cursor + np.arange(count)) % self.capacity
        # The original implementation performs all codec/dtype validations and
        # updates the data arena and FIFO cursor. Tags are committed only after
        # that call succeeds.
        super().add(rollout)
        self.policy_versions[indices] = versions
        self.trajectory_ids[indices] = trajectory_ids
        self._seen_ids.update(map(int, trajectory_ids))

    def sample_with_metadata(self, count):
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError("Sample count must be a nonnegative integer")
        if not self.size:
            raise ValueError("Cannot sample empty replay")
        # Recover the exact indices using an independent copy of the generator.
        # The actual sample is still decoded by the unmodified original method,
        # with exactly its original RNG advancement and sampling-with-replacement.
        shadow_rng = copy.deepcopy(self.rng)
        indices = shadow_rng.integers(self.size, size=count)
        rollout = super().sample(count)
        metadata = dict(
            policy_versions=self.policy_versions[indices].copy(),
            trajectory_ids=self.trajectory_ids[indices].copy(),
        )
        return rollout, metadata


def merge_rollouts(rollouts):
    """Merge sequentially collected groups on B, retaining full T+1 windows."""
    if not rollouts:
        raise ValueError("At least one rollout is required")
    length = rollouts[0].rewards.shape[0]
    structure = jax.tree.structure(rollouts[0])
    for rollout in rollouts:
        if rollout.rewards.shape[0] != length:
            raise ValueError("All rollout windows must have equal length")
        if jax.tree.structure(rollout) != structure:
            raise ValueError("Rollout structures differ")
    host_rollouts = jax.device_get(rollouts)
    return jax.tree.map(lambda *xs: np.concatenate(xs, axis=1), *host_rollouts)


def _fresh_subset(current, indices):
    # CompactReplay saves only behavior logits, although every original head is
    # still computed by the collector/learner. Match that existing replay schema.
    compact = current.replace(agent_outs={"logits": current.agent_outs["logits"]})
    return jax.tree.map(lambda x: np.asarray(x)[:, indices], jax.device_get(compact))


def choose_batch(replay, current, version, ids, nfresh, fresh_rng):
    """Select an original-size batch and record which entries were forced fresh.

    All current trajectories are generated under one frozen learner version,
    before this function is called. The caller must guarantee that the supplied
    version is the current learner version and must perform no intervening update.

    Baseline: insert current trajectories, then use the original uniform sampler.
    Mixed arms: sample old replay before inserting any of the current group;
    choose distinct current trajectories without replacement; then insert all of
    the current group. All arms start training only after total replay size >=64.
    """
    versions, trajectory_ids = _group_metadata(current, version, ids)
    count = trajectory_ids.size
    if not np.all(versions == versions[0]):
        raise ValueError("Fresh collection group spans more than one policy version")
    if not isinstance(nfresh, (int, np.integer)) or not 0 <= nfresh <= count:
        raise ValueError("Requested fresh count exceeds collected trajectories")
    if nfresh >= BATCH_SIZE:
        raise ValueError("This study requires at least one replay trajectory")
    if replay.capacity < BATCH_SIZE:
        raise ValueError("Replay capacity is smaller than common warmup size")
    if any(int(i) in replay._seen_ids for i in trajectory_ids):
        raise ValueError("The current group was already inserted in replay")

    if min(replay.capacity, replay.size + count) < BATCH_SIZE:
        replay.add(current, versions, trajectory_ids)
        return None, None

    if nfresh == 0:
        replay.add(current, versions, trajectory_ids)
        batch, metadata = replay.sample_with_metadata(BATCH_SIZE)
        metadata["forced_fresh"] = np.zeros(BATCH_SIZE, dtype=bool)
        metadata["fresh_source_indices"] = np.empty(0, dtype=np.int64)
    else:
        # The first eligible group has56 old entries. Sampling62/56 old entries
        # is valid because the released replay sampler samples with replacement.
        old, old_metadata = replay.sample_with_metadata(BATCH_SIZE - nfresh)
        indices = np.asarray(fresh_rng.choice(count, size=nfresh, replace=False), dtype=np.int64)
        fresh = _fresh_subset(current, indices)
        replay.add(current, versions, trajectory_ids)
        batch = merge_rollouts([fresh, old])
        metadata = dict(
            policy_versions=np.concatenate([versions[indices], old_metadata["policy_versions"]]),
            trajectory_ids=np.concatenate([trajectory_ids[indices], old_metadata["trajectory_ids"]]),
            forced_fresh=np.arange(BATCH_SIZE) < nfresh,
            fresh_source_indices=indices,
        )
    metadata["is_current_group"] = np.isin(metadata["trajectory_ids"], trajectory_ids)
    return batch, metadata
