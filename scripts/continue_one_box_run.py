"""Copy completed one-box learners into a longer run without resetting state."""
import argparse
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


def continue_run(parent, output, config_path):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("Prepare continuation on the Runpod GPU")
    config = json.loads(config_path.read_text())
    previous = json.loads((parent / "verification.json").read_text())
    checksums = json.loads((parent / "SHA256SUMS.json").read_text())
    before_config = previous["config"]
    target, start = config["training_steps"], before_config["training_steps"]
    assert target > start
    assert set(config["seeds"]).issubset(before_config["seeds"])
    assert config == dict(before_config, training_steps=target, seeds=config["seeds"],
                          training_evaluate_at=config["training_evaluate_at"])
    before_thresholds = before_config["training_evaluate_at"]
    assert config["training_evaluate_at"][:len(before_thresholds)] == before_thresholds
    assert all(value > start for value in config["training_evaluate_at"][len(before_thresholds):])
    root = Path(__file__).resolve().parents[1]
    # Reporting may change; the environment, learner, architecture and rule may not.
    for name, expected in previous["source_sha256"].items():
        if name != "disco_experiments/one_box_report.py":
            assert digest(root / name) == expected, name
    assert previous["disco103_sha256"] == weight_sha256()
    if (output / "continuation.json").exists():
        existing = json.loads((output / "continuation.json").read_text())
        assert existing["config"] == config and existing["device"] == device.device_kind
        return
    rows = []
    for seed in config["seeds"]:
        prefix = f"disco103_seed{seed}"
        path = parent / prefix / "checkpoint.pkl"
        source_hash = digest(path)
        assert source_hash == checksums[f"{prefix}/checkpoint.pkl"]["sha256"]
        result_path = parent / prefix / "result.json"
        assert digest(result_path) == checksums[f"{prefix}/result.json"]["sha256"]
        result = json.loads(result_path.read_text())
        checkpoint = read_checkpoint(path)
        old_protocol = checkpoint["protocol"]
        assert old_protocol == result["protocol"]
        assert old_protocol["arm"] == "disco103" and old_protocol["seed"] == seed
        assert old_protocol["target"] == result["physical_steps"] == start
        assert old_protocol["config"] == before_config
        assert old_protocol["source_sha256"] == weight_sha256()
        assert old_protocol["jax"] == jax.__version__
        assert int(checkpoint["state"].env_state.steps.sum()) == start
        assert checkpoint["history"] == result["history"]
        assert checkpoint["updates"] == result["updates"]
        payload = {k: v for k, v in checkpoint.items() if k != "protocol"}
        payload_hash = hashlib.sha256(pickle.dumps(payload)).hexdigest()
        checkpoint["protocol"] = dict(old_protocol, target=target, config=config, device=device.device_kind)
        assert payload_hash == hashlib.sha256(pickle.dumps({
            k: v for k, v in checkpoint.items() if k != "protocol"})).hexdigest()
        folder = output / prefix
        folder.mkdir(parents=True, exist_ok=True)
        assert not (folder / "checkpoint.pkl").exists()
        atomic_pickle(folder / "checkpoint.pkl", checkpoint)
        reloaded = read_checkpoint(folder / "checkpoint.pkl")
        jax.tree.map(np.testing.assert_array_equal, checkpoint["state"], reloaded["state"])
        np.testing.assert_array_equal(checkpoint["key"], reloaded["key"])
        save(folder / "progress.json", checkpoint["history"])
        save(output / f"parent_seed{seed}.json", result)
        assert digest(path) == source_hash
        rows.append(dict(seed=seed, starting_moves=start, added_moves=target-start,
            parent_checkpoint_sha256=source_hash,
            resumed_checkpoint_sha256=digest(folder / "checkpoint.pkl"),
            unchanged_training_payload_sha256=payload_hash,
            parent_tail_moves=checkpoint["tail_moves"], parent_updates=checkpoint["updates"],
            parent_protocol=old_protocol, parent_evaluation=result["independent"]))
    save(output / "continuation.json", dict(config=config, device=device.device_kind,
        parent_directory=str(parent), starting_moves_per_seed=start, target_moves_per_seed=target,
        added_moves_per_seed=target-start, checkpoints=rows,
        preserved="Agent, optimizer, rule memory, replay, environment, actor, RNG, counters and history",
        parent_verification_sha256=digest(parent / "verification.json")))
    print(json.dumps({"seeds": config["seeds"], "from": start, "to": target,
                      "device": device.device_kind, "training_state_preserved": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    continue_run(args.parent, args.output, args.config)
