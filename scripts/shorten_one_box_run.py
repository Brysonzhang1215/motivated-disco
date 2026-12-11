"""Apply the user's 10M -> 1M budget reduction to paused one-box checkpoints."""
import hashlib
import json
import pickle
from pathlib import Path

import jax
import numpy as np

from diagnostics.common import save
from disco_experiments.agents import weight_sha256
from disco_experiments.intrinsic_experiment import read_checkpoint
from disco_experiments.intrinsic_scale import digest
from disco_experiments.release_train import atomic_pickle


root = Path(__file__).resolve().parents[1]
new_config = json.loads((root / "configs/disco103_one_box_random.json").read_text())
assert new_config["training_steps"] == 1_000_000
old = root / "results/disco103_one_box_random_10m"
new = root / "results/disco103_one_box_random_1m"
assert old.is_dir() and not new.exists()
rows = []
for seed in new_config["seeds"]:
    folder = old / f"disco103_seed{seed}"
    assert not (folder / "result.json").exists()
    path = folder / "checkpoint.pkl"
    before_hash = digest(path)
    checkpoint = read_checkpoint(path)
    protocol = checkpoint["protocol"]
    assert protocol["arm"] == "disco103" and protocol["seed"] == seed
    assert protocol["target"] == protocol["config"]["training_steps"] == 10_000_000
    assert protocol["source_sha256"] == weight_sha256()
    assert protocol["runner_sha256"] == digest(root / "disco_experiments/intrinsic_scale.py")
    expected_config = dict(protocol["config"], training_steps=1_000_000,
                           training_evaluate_at=new_config["training_evaluate_at"])
    assert expected_config == new_config
    moves = int(checkpoint["state"].env_state.steps.sum())
    assert 0 < moves < 1_000_000
    assert all(r["threshold"] in new_config["training_evaluate_at"] for r in checkpoint["history"])
    payload_hash = hashlib.sha256(pickle.dumps({k: v for k, v in checkpoint.items() if k != "protocol"})).hexdigest()
    checkpoint["protocol"] = dict(protocol, target=1_000_000, config=new_config)
    assert payload_hash == hashlib.sha256(pickle.dumps({k: v for k, v in checkpoint.items() if k != "protocol"})).hexdigest()
    atomic_pickle(path, checkpoint)
    reloaded = read_checkpoint(path)
    jax.tree.map(np.testing.assert_array_equal, checkpoint["state"], reloaded["state"])
    assert reloaded["protocol"] == checkpoint["protocol"]
    rows.append(dict(seed=seed, resumed_physical_steps=moves, before_checkpoint_sha256=before_hash,
                     after_checkpoint_sha256=digest(path), unchanged_training_payload_sha256=payload_hash,
                     previous_protocol=protocol))
old.rename(new)
save(new / "budget_change.json", dict(reason="User reduced debug run to one million moves per seed",
    preserved="Agent, optimizer, rule memory, replay, RNG, counters and evaluation history", checkpoints=rows))
print(json.dumps([{k: v for k, v in row.items() if k != "previous_protocol"} for row in rows], indent=2))
