"""Project the existing randomized rooms to one box, preserving walls and starts.

The two-box solution identifies each box's matching goal. Keep one such pair;
the same solution remains legal after the other box is removed. Oracle actions
are used only to validate the dataset, never as agent inputs or training data.
Run dataset construction and dynamics verification on Runpod.
"""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, dataset_for
from disco_experiments import ROOT

DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def project_board(fixed, variable, actions, retained):
    starts = [tuple(p) for p in np.argwhere(variable == 4)]
    if len(starts) != 2 or int((fixed == 2).sum()) != 2:
        raise ValueError("Expected a two-box source board")
    boxes = {p: i for i, p in enumerate(starts)}
    player, = [tuple(p) for p in np.argwhere(variable == 3)]
    for action in actions:
        dr, dc = DIRECTIONS[int(action)]
        dest = player[0] + dr, player[1] + dc
        if fixed[dest] == 1:
            raise ValueError("Source oracle walks into a wall")
        if dest in boxes:
            beyond = dest[0] + dr, dest[1] + dc
            if fixed[beyond] == 1 or beyond in boxes:
                raise ValueError("Source oracle contains an illegal push")
            boxes[beyond] = boxes.pop(dest)
        player = dest
    if not all(fixed[p] == 2 for p in boxes):
        raise ValueError("Source oracle did not solve both boxes")
    goal, = [p for p, identity in boxes.items() if identity == retained]
    projected_fixed = np.where(fixed == 2, 0, fixed).astype(np.uint8)
    projected_variable = np.where(variable == 4, 0, variable).astype(np.uint8)
    projected_fixed[goal] = 2
    projected_variable[starts[retained]] = 4
    if starts[retained] == goal:
        raise ValueError("Projected board is already solved")
    return projected_fixed, projected_variable


def verify_oracles(arrays, split):
    boards = arrays[split + "_fixed"], arrays[split + "_variable"]
    count = len(boards[0])
    env = DiagnosticEnv(boards, count, num_boxes=1, eval_mode=True)

    @jax.jit
    def replay():
        state, _ = env.reset_ids(jax.random.PRNGKey(89101), jnp.arange(count))
        actions = jnp.asarray(arrays[split + "_oracle_actions"].T)
        def step(state, actions):
            state, ts = env.step(state, jnp.maximum(actions, 0))
            return state, ts.reward
        return jax.lax.scan(step, state, actions)

    state, rewards = jax.device_get(replay())
    np.testing.assert_array_equal(state.solves, np.ones(count))
    np.testing.assert_array_equal(state.return_sum, np.full(count, 10.))
    assert np.all((rewards == 0) | (rewards == 10))
    assert np.all(state.steps <= arrays[split + "_oracle_lengths"])
    return dict(levels=count, solved=count, minimum_solution_steps=int(state.steps.min()),
                maximum_solution_steps=int(state.steps.max()), mean_solution_steps=float(state.steps.mean()))


def prepare(config_path, directory=ROOT / "data/one_box"):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("Prepare and verify this experiment on a Runpod GPU")
    config = json.loads(config_path.read_text())
    source = dataset_for("randomized_two")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert source_hash == config["source_dataset_sha256"]
    arrays, metadata = {}, {}
    with np.load(source, allow_pickle=False) as archive:
        for split, seed in (("train", 181101), ("valid", 181102)):
            fixed, variable = archive[split + "_fixed"], archive[split + "_variable"]
            rng = np.random.default_rng(seed)
            selected = rng.integers(0, 2, len(fixed))
            actions, lengths = archive[split + "_oracle_actions"], archive[split + "_oracle_lengths"]
            projected = [project_board(f, v, a[:n], int(keep)) for f, v, a, n, keep in
                         zip(fixed, variable, actions, lengths, selected, strict=True)]
            arrays[split + "_fixed"] = np.stack([b[0] for b in projected])
            arrays[split + "_variable"] = np.stack([b[1] for b in projected])
            arrays[split + "_oracle_actions"] = actions
            arrays[split + "_oracle_lengths"] = lengths
            np.testing.assert_array_equal(arrays[split + "_fixed"] == 1, fixed == 1)
            np.testing.assert_array_equal(arrays[split + "_variable"] == 3, variable == 3)
            metadata[split] = dict(seed=seed, retained_box_indices=selected.tolist(),
                                   oracle_verification=verify_oracles(arrays, split))
    training_walls = {b.tobytes() for b in arrays["train_fixed"] == 1}
    heldout_walls = {b.tobytes() for b in arrays["valid_fixed"] == 1}
    assert training_walls.isdisjoint(heldout_walls)
    assert len(training_walls) == config["train_levels"]
    assert len(heldout_walls) == config["validation_levels"]
    directory.mkdir(parents=True, exist_ok=True)
    dataset = directory / "levels.npz"
    if dataset.exists():
        with np.load(dataset, allow_pickle=False) as existing:
            assert set(existing.files) == set(arrays)
            for name, value in arrays.items():
                np.testing.assert_array_equal(existing[name], value)
    else:
        np.savez_compressed(dataset, **arrays)
    dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if "dataset_sha256" in config:
        assert config["dataset_sha256"] == dataset_hash
    config["dataset_sha256"] = dataset_hash
    save(config_path, config)
    manifest = dict(task="Randomized one-box debugging task on existing Boxoban walls",
                    num_boxes=1, train_count=config["train_levels"], valid_count=config["validation_levels"],
                    source_dataset_sha256=source_hash, dataset_sha256=dataset_hash,
                    construction="Retain one random box and its oracle-matched goal; keep walls and player start",
                    reward="+10 on completion, zero otherwise", episode_limit=120,
                    oracle_policy="Verification only; never exposed to the agent or replay",
                    gpu=device.device_kind, splits=metadata)
    save(directory / "manifest.json", manifest)
    print(json.dumps({"dataset_sha256": dataset_hash, "verification": {
        split: values["oracle_verification"] for split, values in metadata.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/disco103_one_box_random.json")
    args = parser.parse_args()
    prepare(args.config)
