"""Verify standalone one-box Disco103 discovery and compare its policy with the 8M control."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from diagnostics.common import finite, save
from disco_experiments import ROOT
from disco_experiments.agents import weight_sha256
from disco_experiments.intrinsic_experiment import (
    build, discovery_move_schedule, evaluation_fns, make_lifetime, read_checkpoint,
)
from disco_experiments.intrinsic_scale import digest, final_evaluation


def verify(out):
    assert jax.devices()[0].platform == "gpu"
    reference = json.loads((ROOT / "results/disco103_one_box_random_8m/verification.json").read_text())
    discovery = out / "discovery"
    manifest = json.loads((discovery / "manifest.json").read_text())
    config = manifest["config"]
    for field, value in reference["config"].items():
        if field != "methods":
            assert config[field] == value, field
    assert config["task"] == "randomized_one" and config["seeds"] == [0]
    assert config["methods"] == [manifest["method"]] == ["disco103_further"]
    assert manifest["reward_source"] == "external" and manifest["reference_sha256"] is None
    assert manifest["disco103_sha256"] == reference["disco103_sha256"] == weight_sha256()
    assert manifest["core_sha256"] == digest(Path(__file__).with_name("disco_further.py"))
    summary = json.loads((discovery / "discovery.json").read_text())
    moves = discovery_move_schedule(config, summary)
    assert (summary["lifetimes"], summary["meta_updates"], summary["inner_updates"]) == (128, 8192, 81920)
    assert all(row["query_slots_per_stream"] == [32] * 32 for row in summary["history"])
    assert summary["rule_change_l2"] > 0
    seed = 0
    folder = out / "disco103_further_seed0"
    result = json.loads((folder / "result.json").read_text())
    protocol = result["protocol"]
    assert protocol["config"] == config and protocol["arm"] == manifest["method"] and protocol["seed"] == seed
    assert protocol["source_sha256"] == digest(discovery / "discovery.pkl")
    assert protocol["runner_sha256"] == digest(Path(__file__).with_name("intrinsic_scale.py"))
    assert result["policy_sha256"] == digest(folder / "policy.pkl")
    checkpoint = read_checkpoint(folder / "checkpoint.pkl")
    state = checkpoint["state"]
    assert checkpoint["protocol"] == protocol and checkpoint["history"] == result["history"]
    assert int(state.env_state.steps.sum()) == result["physical_steps"] == config["training_steps"] == 8000000
    assert checkpoint["updates"] == result["updates"] and result["parameter_change_l2"] > 0
    assert bool(jax.jit(finite)(state.learner))
    policy = read_checkpoint(folder / "policy.pkl")
    jax.tree.map(np.testing.assert_array_equal, policy, state.learner.params)
    env, agent = build(config, config["actor_streams"], hybrid=False)
    score = evaluation_fns(agent, config["evaluation_episodes"], config["task"])
    _, initial = make_lifetime(env, agent, config["hidden_size"])(jax.random.PRNGKey(seed))
    initial_score = final_evaluation(initial.learner.params, score, seed, "train")
    assert initial_score == reference["per_seed"]["0"]["initial"]
    new = final_evaluation(jax.device_put(policy), score, seed, "train")
    assert new == result["independent"]
    old = reference["per_seed"]["0"]["disco103"]
    rows = {"Untrained": initial_score, "Published Disco103 (previous 8M run)": old,
            "Further-discovered Disco103": new}
    save(out / "verification.json", dict(config=config, final=rows, discovery_moves=sum(moves),
         discovery_meta_updates=len(moves), rule_change_l2=summary["rule_change_l2"], training_moves=result["physical_steps"],
         training_updates=result["updates"], policy_sha256=result["policy_sha256"], gpu=jax.devices()[0].device_kind))
    lines = ["# Randomized one-box Sokoban with further-discovered Disco103", "",
             "Discovery started from published Disco103 and used external rewards, seed 8501, 128 fresh lifetimes, "
             "64 meta-updates per lifetime and ten agent updates per meta-update. Each update used 32 streams "
             "and 25-transition trajectories, with 32 additional query slots per stream per meta-update.", "",
             f"Discovery took {sum(moves):,} physical moves. The rule was then frozen and a fresh seed-0 "
             "agent trained for 8,000,000 physical moves on the original 256 one-box layouts. Evaluation used "
             "eight sampling banks on these layouts and the original 128 held-out layouts.", "",
             "| Method | Training layouts | Held-out layouts |", "|---|---:|---:|"]
    for label, scores in rows.items():
        cells = []
        for split in ("train", "heldout"):
            s = scores[split]
            cells.append(f"{s['solves']}/{s['episodes']} ({100*s['solves']/s['episodes']:.2f}%)")
        lines.append("| " + " | ".join([label, *cells]) + " |")
    lines += ["", "The published control used zero task-specific discovery and was previously continued "
              "through the 1M and 3M checkpoints. The new agent trained continuously to 8M. "
              "The untrained evaluation reproduced the previous bank counts. Reloading the new saved policy "
              "reproduced every final bank count. This comparison uses one discovery seed and one agent seed."]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args().output)
