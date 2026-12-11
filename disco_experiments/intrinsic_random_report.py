"""Reload and verify randomized Sokoban policies on the Runpod GPU."""
import argparse
import json
from pathlib import Path

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostics.common import save
from disco_experiments.agents import weight_sha256
from disco_experiments.intrinsic_experiment import (
    build, discovery_move_schedule, evaluation_fns, make_lifetime, read_checkpoint,
)
from disco_experiments.intrinsic_scale import digest, final_evaluation

LABELS = {"hybrid10": "Learned intrinsic reward", "disco103_further": "Further-discovered Disco103",
          "initial": "Untrained agent"}
COLORS = {"hybrid10": "#b75b21", "disco103_further": "#19795b", "initial": "#75808e"}
TASKS = (("train", "256 training layouts"), ("heldout", "128 held-out layouts"))


def read(path):
    return json.loads(path.read_text())


def pooled(rows):
    solves = sum(r["solves"] for r in rows)
    episodes = sum(r["episodes"] for r in rows)
    return dict(solves=solves, episodes=episodes, percent=100 * solves / episodes)


def report(out, intrinsic, arms):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("Verify policies on a Runpod GPU")
    config = read(intrinsic / "manifest.json")["config"]
    assert config["task"] == "randomized_two"
    target = config["training_steps"]
    thresholds = sorted({s for s in config["training_evaluate_at"] if s < target} | {target})
    folders = {"hybrid10": intrinsic, "disco103_further": out / "discovery"}
    costs, hashes, schedules = {}, {}, {}
    for arm in arms:
        folder = folders[arm]
        manifest, metadata = read(folder / "manifest.json"), read(folder / "discovery.json")
        assert manifest["config"] == config and manifest["disco103_sha256"] == weight_sha256()
        core = "intrinsic.py" if arm == "hybrid10" else "disco_further.py"
        assert manifest["core_sha256"] == digest(Path(__file__).with_name(core))
        schedules[arm] = discovery_move_schedule(config, metadata)
        hashes[arm] = digest(folder / "discovery.pkl")
        costs[arm] = {k: metadata[k] for k in (
            "physical_steps", "meta_updates", "inner_updates", "lifetimes", "seconds")}
        if arm == "hybrid10":
            assert all(v > 0 for v in metadata["param_change_l2"].values())
        else:
            assert metadata["reward_source"] == "external" and metadata["rule_change_l2"] > 0
    if len(arms) == 2:
        assert schedules[arms[0]] == schedules[arms[1]]

    env, agent = build(config, config["actor_streams"], hybrid=False)
    reset = make_lifetime(env, agent, config["hidden_size"])
    score = evaluation_fns(agent, config["evaluation_episodes"], config["task"])
    seeds, runs = {}, {}
    for seed in config["seeds"]:
        _, initial = reset(jax.random.PRNGKey(seed))
        seeds[seed] = {"initial": final_evaluation(initial.learner.params, score, seed, "train")}
        for arm in arms:
            folder = out / f"{arm}_seed{seed}"
            result = read(folder / "result.json")
            protocol = result["protocol"]
            assert result["physical_steps"] == protocol["target"] == target
            assert protocol["arm"] == arm and protocol["seed"] == seed
            assert protocol["device"] == device.device_kind and protocol["config"] == config
            assert protocol["source_sha256"] == hashes[arm]
            assert protocol["runner_sha256"] == digest(Path(__file__).with_name("intrinsic_scale.py"))
            assert result["policy_sha256"] == digest(folder / "policy.pkl")
            assert [r["threshold"] for r in result["history"]] == thresholds
            assert result["learner_finite"] and result["parameter_change_l2"] > 0
            checkpoint = read_checkpoint(folder / "checkpoint.pkl")
            assert checkpoint["protocol"] == protocol and checkpoint["history"] == result["history"]
            state = checkpoint["state"]
            assert int(state.env_state.steps.sum()) == target
            warmup = (config["replay_batch"] + config["actor_streams"] - 1) // config["actor_streams"] - 1
            assert checkpoint["updates"] == result["updates"] == result["collections"] - warmup
            assert int(state.env_state.solves.sum()) == result["training_solves"]
            assert int(state.env_state.episodes.sum()) == result["training_episodes"]
            assert 0 <= result["tail_moves"] < config["actor_streams"] * config["rollout_length"]
            policy = read_checkpoint(folder / "policy.pkl")
            jax.tree.map(np.testing.assert_array_equal, policy, state.learner.params)
            assert all(np.isfinite(v).all() for v in jax.tree.leaves(state.learner))
            del state, checkpoint
            verified = final_evaluation(jax.device_put(policy), score, seed, "train")
            assert verified == result["independent"]
            assert verified["train"]["episodes"] == 8 * config["train_levels"]
            assert verified["heldout"]["episodes"] == 8 * config["validation_levels"]
            seeds[seed][arm], runs[arm, seed] = verified, result
            print(f"Verified {arm} seed {seed}: exact moves, saved weights and all evaluation banks", flush=True)
        starts = [runs[arm, seed]["history"][0] for arm in arms]
        assert all(all(row[t] == starts[0][t] for t, _ in TASKS) for row in starts)

    totals = {arm: {t: pooled([s[arm][t] for s in seeds.values()]) for t, _ in TASKS}
              for arm in (*arms, "initial")}
    curves = {arm: [dict(threshold=threshold, **{
        t: pooled([runs[arm, s]["history"][i][t] for s in seeds]) for t, _ in TASKS})
        for i, threshold in enumerate(thresholds)] for arm in arms}
    stem = "intrinsic" if arms == ["hybrid10"] else "comparison" if len(arms) == 2 else arms[0]
    save(out / f"{stem}.json", dict(config=config, gpu=device.device_kind, arms=arms,
         training_moves=sum(r["physical_steps"] for r in runs.values()), discovery=costs,
         discovery_sha256=hashes, final=totals, paired_seed_evaluations=seeds, checkpoint_curve=curves,
         runs={f"{arm}_seed{seed}": {k: r[k] for k in (
             "physical_steps", "updates", "training_solves", "training_episodes", "policy_sha256", "seconds")}
             for (arm, seed), r in runs.items()}))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax, (task, title) in zip(axes, TASKS, strict=True):
        for arm in arms:
            ax.plot([r["threshold"] / 1e6 for r in curves[arm]],
                    [r[task]["percent"] for r in curves[arm]], marker="o",
                    color=COLORS[arm], label=LABELS[arm])
        ax.set(title=title, xlabel="Fresh-agent training moves (millions)", ylabel="Episodes solved (%)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Randomized two-box Sokoban · mean across three agent seeds\n"
                 "Checkpoint samples: one episode per layout per seed")
    fig.savefig(out / f"{stem}.png", dpi=180)
    plt.close(fig)

    text = ["# Randomized two-box Sokoban", "",
        f"Each method trains three fresh agents for exactly {target:,} physical moves each. "
        "Every training episode samples one of 256 solvable layouts. Evaluation uses those training layouts "
        "and 128 held-out layouts with disjoint wall arrangements. Success earns +10; all other rewards "
        "are zero; an episode lasts at most 120 moves.", "",
        "| Method | Training layouts | Held-out layouts |", "|---|---:|---:|"]
    for arm in (*arms, "initial"):
        text.append("| " + " | ".join([LABELS[arm]] + [
            f"{totals[arm][t]['solves']:,}/{totals[arm][t]['episodes']:,} ({totals[arm][t]['percent']:.2f}%)"
            for t, _ in TASKS]) + " |")
    text += ["", "Final evaluation uses eight action-sampling banks per layout and agent seed. "
             "The verification pass reloaded every saved policy and training checkpoint and reproduced "
             "all bank-level solve counts. Evaluation never updates the agent.", "",
             "| Method | Agent seed | Training solve rate | Held-out solve rate |", "|---|---:|---:|---:|"]
    for arm in arms:
        for seed in seeds:
            text.append("| " + " | ".join([LABELS[arm], str(seed)] + [
                f"{100 * seeds[seed][arm][t]['solves'] / seeds[seed][arm][t]['episodes']:.2f}%"
                for t, _ in TASKS]) + " |")
    text += ["", f"![Learning curves]({stem}.png)", "",
        "The checkpoint curves use one action-sampling bank per layout and seed. The final table "
        "uses eight independent banks, so its percentages can differ from the last plotted point.", "",
        "Discovery uses 128 fresh-agent lifetimes, 16 meta-updates per lifetime, 10 agent updates per "
        "meta-update, 32 environment streams, 25-transition trajectories and 32 query slots per stream. "
        "The gradient passes through 10 agent updates. All methods share discovery seed 8501. "
        "Each method produces one learned rule; the three fresh-agent seeds do not measure variability "
        "across independent discovery runs.", "",
        "The intrinsic rule and its outer critic receive generated intrinsic rewards. External rewards "
        "enter the intrinsic-reward and lifetime-value networks. Fresh-agent training freezes the learned "
        "rule and reward generator. Further-discovered Disco103 starts from the published rule and "
        "uses external rewards with its original network.", "",
        "Fresh-agent training uses two actor streams, 28-transition trajectories, replay batches of 64 "
        "trajectories and replay capacity 1,024. One complete collection triggers one update after replay "
        "warm-up. Explicit reset slots and evaluation moves are excluded from the training budget.", "",
        "| Method | Discovery moves | Meta-updates | Agent updates |", "|---|---:|---:|---:|"]
    for arm, c in costs.items():
        text.append(f"| {LABELS[arm]} | {c['physical_steps']:,} | {c['meta_updates']:,} | {c['inner_updates']:,} |")
    text += ["", f"Runpod GPU: {device.device_kind}. [Verified counts and provenance]({stem}.json)", ""]
    (out / f"{stem.upper()}_REPORT.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("hybrid10", "disco103_further", "both"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intrinsic", type=Path, required=True)
    args = parser.parse_args()
    arms = ["hybrid10", "disco103_further"] if args.arm == "both" else [args.arm]
    report(args.output, args.intrinsic, arms)
