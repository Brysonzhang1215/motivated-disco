"""Verify saved original-Disco policies and report randomized one-box results."""
import argparse
import json
from pathlib import Path

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostics.common import save
from disco_experiments import ROOT
from disco_experiments.agents import weight_sha256
from disco_experiments.intrinsic_experiment import build, evaluation_fns, make_lifetime, read_checkpoint
from disco_experiments.intrinsic_scale import digest, final_evaluation


def pooled(rows):
    solves = sum(r["solves"] for r in rows)
    episodes = sum(r["episodes"] for r in rows)
    return dict(solves=solves, episodes=episodes, percent=100 * solves / episodes)


def report(out, config_path):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("Verify saved policies on Runpod")
    config = json.loads(config_path.read_text())
    assert config["task"] == "randomized_one" and config["methods"] == ["disco103"]
    continuation_path = out / "continuation.json"
    continuation = json.loads(continuation_path.read_text()) if continuation_path.exists() else None
    if continuation is not None:
        assert continuation["config"] == config and continuation["device"] == device.device_kind
    target = config["training_steps"]
    thresholds = sorted({s for s in config["training_evaluate_at"] if s < target} | {target})
    env, agent = build(config, config["actor_streams"], hybrid=False)
    reset = make_lifetime(env, agent, config["hidden_size"])
    score = evaluation_fns(agent, config["evaluation_episodes"], config["task"])
    seeds, runs = {}, {}
    for seed in config["seeds"]:
        _, initial = reset(jax.random.PRNGKey(seed))
        start = final_evaluation(initial.learner.params, score, seed, "train")
        folder = out / f"disco103_seed{seed}"
        result = json.loads((folder / "result.json").read_text())
        protocol = result["protocol"]
        assert result["physical_steps"] == protocol["target"] == target
        assert protocol["arm"] == "disco103" and protocol["seed"] == seed
        assert protocol["config"] == config and protocol["device"] == device.device_kind
        assert protocol["source_sha256"] == weight_sha256()
        assert protocol["runner_sha256"] == digest(Path(__file__).with_name("intrinsic_scale.py"))
        assert result["policy_sha256"] == digest(folder / "policy.pkl")
        assert [r["threshold"] for r in result["history"]] == thresholds
        assert result["learner_finite"] and result["parameter_change_l2"] > 0
        if continuation is not None:
            parent = json.loads((out / f"parent_seed{seed}.json").read_text())
            assert result["physical_steps"] - parent["physical_steps"] == continuation["added_moves_per_seed"]
            assert result["updates"] > parent["updates"]
            assert result["history"][:len(parent["history"])] == parent["history"]
        checkpoint = read_checkpoint(folder / "checkpoint.pkl")
        assert checkpoint["protocol"] == protocol and checkpoint["history"] == result["history"]
        state = checkpoint["state"]
        assert int(state.env_state.steps.sum()) == target
        warmup = (config["replay_batch"] + config["actor_streams"] - 1) // config["actor_streams"] - 1
        assert checkpoint["updates"] == result["updates"] == result["collections"] - warmup
        assert int(state.env_state.solves.sum()) == result["training_solves"]
        assert int(state.env_state.episodes.sum()) == result["training_episodes"]
        assert all(np.isfinite(v).all() for v in jax.tree.leaves(state.learner))
        policy = read_checkpoint(folder / "policy.pkl")
        jax.tree.map(np.testing.assert_array_equal, policy, state.learner.params)
        del state, checkpoint
        verified = final_evaluation(jax.device_put(policy), score, seed, "train")
        assert verified == result["independent"]
        assert verified["train"]["episodes"] == 8 * config["train_levels"]
        assert verified["heldout"]["episodes"] == 8 * config["validation_levels"]
        seeds[str(seed)] = dict(initial=start, disco103=verified)
        if continuation is not None:
            seeds[str(seed)]["previous"] = parent["independent"]
        runs[str(seed)] = result
        print(f"Verified seed {seed}: exact moves, checkpoint, policy and evaluation banks", flush=True)
    methods = ("initial", "previous", "disco103") if continuation is not None else ("initial", "disco103")
    totals = {method: {task: pooled([row[method][task] for row in seeds.values()])
                       for task in ("train", "heldout")} for method in methods}
    curves = [dict(threshold=threshold, **{task: pooled([r["history"][i][task] for r in runs.values()])
              for task in ("train", "heldout")}) for i, threshold in enumerate(thresholds)]
    source_hashes = {name: digest(ROOT / name) for name in (
        "diagnostics/env.py", "disco_experiments/intrinsic_experiment.py",
        "disco_experiments/intrinsic_scale.py", "disco_experiments/one_box_data.py",
        "disco_experiments/one_box_report.py", "vendor/disco_rl/disco_rl/agent.py",
        "vendor/disco_rl/disco_rl/networks/nets.py", "vendor/disco_rl/disco_rl/update_rules/disco.py")}
    save(out / "verification.json", dict(config=config, gpu=device.device_kind,
        discovery_moves=0, training_moves=target * len(seeds), disco103_sha256=weight_sha256(),
        additional_training_moves=continuation["added_moves_per_seed"] * len(seeds) if continuation else target * len(seeds),
        continuation=continuation,
        source_sha256=source_hashes, final=totals, per_seed=seeds, checkpoint_curve=curves,
        checks="Policies and full checkpoints reloaded; all eight evaluation banks reproduced",
        runs={seed: {k: r[k] for k in ("physical_steps", "updates", "training_solves",
             "training_episodes", "policy_sha256", "seconds")} for seed, r in runs.items()}))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for ax, task, title in zip(axes, ("train", "heldout"),
                             ("256 training layouts", "128 held-out layouts"), strict=True):
        for seed, result in runs.items():
            if len(runs) == 1:
                continue
            ax.plot([r["threshold"] / 1e6 for r in result["history"]],
                    [100 * r[task]["solves"] / r[task]["episodes"] for r in result["history"]],
                    alpha=.32, linewidth=1, label=f"Seed {seed}")
        ax.plot([r["threshold"] / 1e6 for r in curves], [r[task]["percent"] for r in curves],
                color="#185f8c", marker="o", linewidth=2,
                label="Mean" if len(runs) > 1 else f"Seed {next(iter(runs))}")
        ax.set(title=title, xlabel="Training moves (millions)", ylabel="Episodes solved (%)", ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Original Disco103 · randomized one-box Sokoban")
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)
    agent_label = "agent" if len(seeds) == 1 else "agents"
    seed_label = "seed" if len(seeds) == 1 else "seeds"
    opening = (f"Continued the same {len(seeds)} {agent_label} ({seed_label} {', '.join(seeds)}) from "
               f"{continuation['starting_moves_per_seed']:,} to {target:,} physical moves each, "
               f"adding exactly {continuation['added_moves_per_seed']:,} moves per seed. "
               if continuation else f"{len(seeds)} fresh agents each trained for exactly {target:,} physical moves. ")
    lines = ["# Original Disco103 on randomized one-box Sokoban", "", opening +
        "Only the published, frozen Disco103 rule was used; no further discovery or intrinsic rewards.", "",
        "| Agent | Training layouts | Held-out layouts |", "|---|---:|---:|"]
    labels = {"initial": "Untrained", "disco103": f"Original Disco103 at {target:,} moves"}
    if continuation is not None:
        labels["previous"] = f"Same {seed_label} at {continuation['starting_moves_per_seed']:,} moves"
    for method in methods:
        title = labels[method]
        lines.append("| " + " | ".join([title] + [
            f"{totals[method][task]['solves']:,}/{totals[method][task]['episodes']:,} ({totals[method][task]['percent']:.2f}%)"
            for task in ("train", "heldout")]) + " |")
    lines += ["", "| Seed | Training solve rate | Held-out solve rate |", "|---|---:|---:|"]
    for seed, row in seeds.items():
        lines.append("| " + " | ".join([seed] + [
            f"{100 * row['disco103'][task]['solves'] / row['disco103'][task]['episodes']:.2f}%"
            for task in ("train", "heldout")]) + " |")
    lines += ["", "![Learning curves](learning_curves.png)", "",
        "The task keeps the previous randomized two-box experiment's 256 training and 128 validation "
        "wall layouts and player starts. One box and its matched goal are retained per room, chosen "
        "with fixed random seeds. Training samples a room on each episode reset. All 384 one-box "
        "solutions were verified with the actual environment. Train and validation walls are disjoint.", "",
        "Architecture and training are unchanged: released MLP512×512, action LSTM128, all prediction "
        "and auxiliary heads, two actor streams, 28-transition collections, replay batch 64/capacity 1024, "
        "and learning rate 0.0003. Each full collection triggers one update after replay warm-up. "
        "The agent sees four stacked frames. Reward is +10 for completion and zero otherwise, with "
        "a 120-move episode limit. Oracle actions are used only to verify levels.", "",
        "Final results use eight independent action-sampling banks per layout and agent seed; the "
        "curves use one bank. Saved policies and full checkpoints were reloaded and all final bank "
        "counts reproduced. Reset slots and evaluation interactions are excluded from training moves. "
        "Held-out performance describes these 128 validation rooms, not the official four-box benchmark.", "",
        f"Runpod GPU: {device.device_kind}. [Verification and provenance](verification.json).", ""]
    if continuation is not None:
        parent_gpu = ", ".join(sorted({row["parent_protocol"]["device"] for row in continuation["checkpoints"]}))
        parent_name = Path(continuation["parent_directory"]).name
        lines += ["The continuation preserves the saved agent, optimizer, replay, environment, actor, "
                  "random state and counters. Earlier results remain intact; all comparisons here use "
                  f"only the continued {seed_label}. Parent checkpoint GPU: {parent_gpu}. "
                  f"This segment: {device.device_kind}. "
                  "Short partial collections at earlier stopping points remain part of the interaction "
                  "count and were not inserted into replay, matching the original stopping protocol. "
                  f"[Parent report](../{parent_name}/REPORT.md). "
                  "[Continuation audit](continuation.json).", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/disco103_one_box_random_1m")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/disco103_one_box_random.json")
    args = parser.parse_args()
    report(args.output, args.config)
