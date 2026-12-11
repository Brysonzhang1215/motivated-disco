"""Verify frozen policies and summarize the paired million-move Sokoban comparison."""
import argparse
import json
from pathlib import Path

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from diagnostics.common import save
from disco_experiments.intrinsic_experiment import (
    build, discovery_move_schedule, evaluation_fns, make_lifetime, read_checkpoint,
)
from disco_experiments.intrinsic_scale import ARMS, MILESTONES, OUTPUT, digest, final_evaluation, paths


LABELS = {"disco103": "Released Disco103", "disco103_further": "Further-discovered Disco103",
          "hybrid10": "Learned intrinsic reward", "initial": "Fresh agent"}
COLORS = {"disco103": "#47627d", "disco103_further": "#19795b", "hybrid10": "#bb5c21"}
TASKS = (("fixed", "Training puzzle"), ("heldout", "128 held-out layouts"))


def read(path):
    return json.loads(path.read_text())


def pooled(samples):
    solves = sum(s["solves"] for s in samples)
    episodes = sum(s["episodes"] for s in samples)
    return dict(solves=solves, episodes=episodes, percent=100*solves/episodes,
                mean_external_return=10*solves/episodes)


def plot(out, seeds, curves, totals):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), gridspec_kw={"height_ratios": [1.6, 1]})
    fig.subplots_adjust(top=.85, bottom=.10, left=.10, right=.98, hspace=.66, wspace=.27)
    fig.suptitle("One million moves on two-box Sokoban", x=.10, y=.985,
                 ha="left", fontsize=18, fontweight="bold")
    for col, (task, title) in enumerate(TASKS):
        progress, final = axes[:, col]
        progress.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=8)
        for x, arm in enumerate(ARMS):
            log = curves[arm]
            progress.plot([row["mean_actual_moves"]/1e6 for row in log],
                          [row[task]["percent"] for row in log],
                          color=COLORS[arm], marker="o", markersize=4, linewidth=1.8, label=LABELS[arm])
            for i, s in enumerate(seeds):
                score = seeds[s][arm][task]
                final.scatter(x + (i-1)*.10, 100*score["solves"]/score["episodes"],
                              color=COLORS[arm], alpha=.65, s=27, zorder=3)
            final.plot([x-.22, x+.22], [totals[arm][task]["percent"]]*2,
                       lw=2.5, color=COLORS[arm], zorder=4)
        progress.set_xlabel("Training moves (millions)")
        progress.set_xticks([0, .25, .50, .75, 1])
        final.set_xticks(range(3), ["Released", "Further Disco", "Intrinsic"])
        final.set_xlim(-.45, 2.45)
        final.set_title("Final policies · 8 evaluation banks", loc="left", fontsize=11, pad=8)
        for ax in (progress, final):
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
        if col == 0:
            progress.set_ylabel("Episodes solved (%)")
            final.set_ylabel("Episodes solved (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.09,.948), ncol=3, frameon=False)
    fig.text(.10,.022,"Upper panels use one paired action bank per seed. Lower panels show individual seeds and their pooled rate.",
             fontsize=9, color="#4c5560")
    fig.savefig(out / "comparison.png", dpi=180, facecolor="white")
    plt.close(fig)


def report(out, ten_discovery):
    if jax.devices()[0].platform != "gpu":
        raise RuntimeError("Verify saved policies on the Runpod GPU")
    config = read(ten_discovery / "manifest.json")["config"]
    env, agent = build(config, config["actor_streams"], hybrid=False)
    start = make_lifetime(env, agent, config["hidden_size"])
    score = evaluation_fns(agent, config["evaluation_episodes"])
    costs = {}
    hashes = {}
    schedules = []
    for arm, folder in (("disco103_further", out / "discovery"), ("hybrid10", ten_discovery)):
        metadata = read(folder / "discovery.json")
        costs[arm] = {k: metadata[k] for k in ("physical_steps", "meta_updates", "inner_updates", "lifetimes")}
        manifest = read(folder / "manifest.json")
        costs[arm]["devices"] = manifest.get("devices", [manifest.get("device")])
        assert manifest["config"] == config and manifest["disco103_sha256"] == "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa"
        schedules.append(discovery_move_schedule(config, metadata))
        hashes[arm] = digest(folder / "discovery.pkl")
    assert schedules[0] == schedules[1]
    external = read(out / "discovery/discovery.json")
    assert external["rule_change_l2"] > 0 and external["reward_source"] == "external"
    costs["disco103_further"]["support_solves"] = round(sum(r["support_external"] for r in external["history"])/10)
    costs["disco103_further"]["query_solves"] = round(external["query_external"]/10)

    seeds, runs = {}, {}
    for seed in config["seeds"]:
        _, initial = start(jax.random.PRNGKey(seed))
        seeds[seed] = {"initial": final_evaluation(initial.learner.params, score, seed)}
        for arm in ARMS:
            folder = out / f"{arm}_seed{seed}"
            result = read(folder / "result.json")
            assert result["physical_steps"] == result["protocol"]["target"] == 1_000_000
            assert result["protocol"]["arm"] == arm and result["protocol"]["seed"] == seed
            assert result["protocol"]["device"] == jax.devices()[0].device_kind
            assert result["protocol"]["config"] == config
            assert result["policy_sha256"] == digest(folder / "policy.pkl")
            assert [r["threshold"] for r in result["history"]] == list(MILESTONES)
            assert result["learner_finite"] and result["parameter_change_l2"] > 0
            checkpoint = read_checkpoint(folder / "checkpoint.pkl")
            assert checkpoint["protocol"] == result["protocol"] and checkpoint["history"] == result["history"]
            assert int(checkpoint["state"].env_state.steps.sum()) == result["physical_steps"]
            assert checkpoint["updates"] == result["updates"] == result["collections"] - 31
            assert int(checkpoint["state"].env_state.solves.sum()) == result["training_solves"]
            assert int(checkpoint["state"].env_state.episodes.sum()) == result["training_episodes"]
            assert 0 <= result["tail_moves"] < config["actor_streams"] * config["rollout_length"]
            policy = read_checkpoint(folder / "policy.pkl")
            jax.tree.map(np.testing.assert_array_equal, policy, checkpoint["state"].learner.params)
            assert all(np.isfinite(v).all() for v in jax.tree.leaves(checkpoint["state"].learner))
            del checkpoint
            if arm in hashes:
                assert result["protocol"]["source_sha256"] == hashes[arm]
            else:
                assert result["protocol"]["source_sha256"] == "dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa"
            independently_scored = final_evaluation(jax.device_put(policy), score, seed)
            assert independently_scored == result["independent"]
            seeds[seed][arm] = independently_scored
            runs[arm, seed] = result
            print(f"Verified {arm} seed {seed}, checkpoint, weights and all 16 evaluation banks", flush=True)

    totals = {arm: {t: pooled([s[arm][t] for s in seeds.values()]) for t, _ in TASKS}
              for arm in (*ARMS, "initial")}
    curves = {}
    for arm in ARMS:
        curves[arm] = []
        for i, threshold in enumerate(MILESTONES):
            histories = [runs[arm, seed]["history"][i] for seed in seeds]
            curves[arm].append(dict(threshold=threshold,
                mean_actual_moves=float(np.mean([h["physical_steps"] for h in histories])),
                **{task: pooled([h[task] for h in histories]) for task, _ in TASKS}))
    diffs = {f"{a}_minus_{b}": {t: totals[a][t]["percent"]-totals[b][t]["percent"] for t, _ in TASKS}
             for a, b in (("disco103_further","disco103"), ("hybrid10","disco103"),
                          ("disco103_further","hybrid10"))}
    online = {a: pooled([dict(solves=runs[a,s]["training_solves"],episodes=runs[a,s]["training_episodes"])
                         for s in seeds]) for a in ARMS}
    for s in seeds:
        starts = [runs[a,s]["history"][0] for a in ARMS]
        assert all(row["fixed"] == starts[0]["fixed"] and row["heldout"] == starts[0]["heldout"] for row in starts)
    save(out / "comparison.json", dict(
        training_moves=sum(r["physical_steps"] for r in runs.values()), discovery=costs,
        final=totals, online_training=online, percentage_point_differences=diffs, paired_seed_evaluations=seeds,
        gpu=jax.devices()[0].device_kind, further_rule_change_l2=external["rule_change_l2"],
        discovery_sha256=hashes, checkpoint_curve=curves, independent_bank_seed_base=1711900,
        runs={f"{arm}_seed{seed}": {k:r[k] for k in (
              "physical_steps","collections","updates","training_solves","training_episodes","tail_moves",
              "last_learning_collection_steps","policy_sha256","parameter_change_l2","seconds")}
              for (arm,seed),r in runs.items()}))
    plot(out, seeds, curves, totals)
    text = ["# Further discovery of Disco103 on two-box Sokoban", "",
            "Each method trained three fresh agents from paired policy seeds. Each agent took exactly 1,000,000 physical moves on the same two-box puzzle. Each final score pools 3,072 sampled-policy episodes across three seeds and eight action-sampling banks. A solve earns +10 and an episode lasts at most 120 moves.", "",
            "| Method | Training puzzle | 128 held-out layouts |",
            "|---|---:|---:|"]
    for arm in (*ARMS, "initial"):
        text.append("| " + " | ".join([LABELS[arm]] + [
            f"{totals[arm][t]['solves']:,}/3,072 ({totals[arm][t]['percent']:.2f}%)" for t, _ in TASKS]) + " |")
    for other in ("disco103","hybrid10"):
        change = diffs[f"disco103_further_minus_{other}"]
        text.extend(["", f"Relative to {LABELS[other]}, further-discovered Disco103 scored "
                     f"{change['fixed']:+.2f} percentage points on the training puzzle and "
                     f"{change['heldout']:+.2f} points on held-out layouts."])
    text.extend(["", "## Paired seed results", "",
                 "Each cell contains the number solved out of 1,024 episodes. Each held-out bank evaluates every layout once.", "",
                 "| Seed | Released fixed | Further Disco fixed | Intrinsic fixed | Released held-out | Further Disco held-out | Intrinsic held-out |",
                 "|---:|---:|---:|---:|---:|---:|---:|"])
    for seed, methods in seeds.items():
        text.append("| "+" | ".join([str(seed)]+[str(methods[a][t]["solves"]) for t,_ in TASKS for a in ARMS])+" |")
    text.extend(["", "![Training curves and final seed-level solve rates](comparison.png)", "",
                 "The upper panels use the same 128 sampled episodes per task and seed at every checkpoint. The final table and lower panels use eight separate banks shared by all methods.", "",
                 "## What changed between 25,000 and 1,000,000 moves", "",
                 "These evaluations reuse the same action draws at both budgets, with 384 episodes per cell. The 25,000-move checkpoint is the first complete collection at or above that threshold.", "",
                 "| Method | Training puzzle at 25k | Training puzzle at 1M | Held-out at 25k | Held-out at 1M |",
                 "|---|---:|---:|---:|---:|"])
    for arm in ARMS:
        cells = [f"{curves[arm][i][t]['percent']:.2f}%" for t, _ in TASKS for i in (1, -1)]
        text.append("| " + " | ".join([LABELS[arm], *cells]) + " |")
    text.extend(["",
                 "## Discovery and transfer", "",
                 "| Locally adapted rule | Meta-updates | Agent updates during discovery | Discovery moves |",
                 "|---|---:|---:|---:|"])
    for arm in ARMS[1:]:
        c = costs[arm]
        text.append(f"| {LABELS[arm]} | {c['meta_updates']:,} | {c['inner_updates']:,} | {c['physical_steps']:,} |")
    counts = costs["disco103_further"]
    text.extend(["", f"All discovery trajectories came from the training puzzle. During further discovery, the agent solved it "
                 f"{counts['support_solves']} times in the trajectories used for agent updates and "
                 f"{counts['query_solves']} times in the trajectories used to evaluate those updates. "
                 f"The L2 change in the released rule weights was {external['rule_change_l2']:.4f}. "
                 "[Discovery history](discovery/discovery.json)"])
    text.extend(["", "Released Disco103 used the published weights with the real +10 solve reward. Further-discovered Disco103 started from those exact weights, kept the original input channels and network, and optimized the released policy-gradient objective, V-trace value function, entropy regularizers, target means and target-policy KL on the same real reward. The intrinsic arm used the saved 10-update reward generator and rule. Its lifetime critic used real returns and its Disco rule received generated rewards.", "",
                 f"Both discovery runs used {config['lifetimes']} lifetimes, {config['windows_per_lifetime']} rounds per lifetime, and {config['inner_steps']} agent updates per round. Each update used {config['meta_streams']} trajectories of {config['inner_length']} transitions. The intrinsic system collected {config['query_length']} grading slots per stream with the updated policy. Further discovery matched the physical moves in every round and sampled its grading trajectories with the pre-update policy, as in the released notebook.", "",
                 f"All nine fresh-agent training runs and final evaluations used the same Runpod {jax.devices()[0].device_kind}. The frozen rules shared an agent architecture, optimizer, learning rate (0.0003), two actor streams, 28-step trajectories, and uniform replay (batch 64, capacity 1,024). Each complete collection triggered one agent update once replay had 64 trajectories. Resets and evaluations were excluded from the move budget.", "",
                 "| Fresh-agent updates during the 1M moves | Seed 0 | Seed 1 | Seed 2 |",
                 "|---|---:|---:|---:|"])
    for arm in ARMS:
        text.append("| " + " | ".join([LABELS[arm]] + [f"{runs[arm,s]['updates']:,}" for s in seeds]) + " |")
    text.extend(["", "A reset occupies a collection slot. Agents that finished episodes in fewer moves could complete more collections and learner updates within the same physical-move budget.", "",
                 "## Success during training", "",
                 "These counts include all completed training episodes across all three seeds, including early exploration.", "",
                 "| Method | Solved training episodes | Completed training episodes | Solve rate |",
                 "|---|---:|---:|---:|"])
    for a in ARMS:
        row=online[a]
        text.append(f"| {LABELS[a]} | {row['solves']:,} | {row['episodes']:,} | {row['percent']:.2f}% |")
    text.extend(["", "Each discovery condition contributed one learned rule. Three fresh-agent seeds measure variability for those fixed rules. The training distribution contained one puzzle, and the held-out evaluation used the same 128 validation layouts for every method.", ""])
    text.extend(["The verification pass reloaded every final policy and its full training checkpoint, checked finite learner state and the exact move and update counters, and reproduced all per-bank solve counts from the saved weights.", "",
                 "[Counts, learning curves, discovery costs and policy digests](comparison.json)", ""])
    (out / "REPORT.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--inner10", type=Path, default=paths("hybrid10")[1])
    args = parser.parse_args()
    report(args.output, args.inner10)
