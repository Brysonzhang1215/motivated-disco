"""Verify paired one-box policies for the 128-environment discovery comparison."""
import argparse
import json
from pathlib import Path
import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from diagnostics.common import finite, save
from disco_experiments.agents import weight_sha256
from disco_experiments.intrinsic_experiment import build, discovery_move_schedule, evaluation_fns, make_lifetime, read_checkpoint
from disco_experiments.intrinsic_scale import digest, final_evaluation

def read(p):
    return json.loads(p.read_text())

def verify_rule(folder, expected):
    manifest = read(folder / "manifest.json")
    c = manifest["config"]
    assert c["task"] == "randomized_one" and [c[k] for k in ("meta_streams","inner_length","query_length")] == expected
    assert c["lifetimes"] == 128 and c["windows_per_lifetime"] == 64 and c["inner_steps"] == 10
    assert manifest["disco103_sha256"] == weight_sha256() and manifest["reward_source"] == "external"
    assert manifest["core_sha256"] == digest(Path(__file__).with_name("disco_further.py"))
    summary = read(folder/"discovery.json")
    schedule = discovery_move_schedule(c,summary)
    h = summary["history"]
    assert all(r["query_slots_per_stream"] == [expected[2]] * expected[0] for r in h)
    return c, dict(moves=sum(schedule), meta_updates=len(h), query_solves=sum(r["query_external"] for r in h)/10,
                   zero_query_reward=sum(r["query_external"] == 0 for r in h), sha256=digest(folder/"discovery.pkl"))

def verify_policy(folder, arm, rule_hash, config, score):
    result = read(folder / "result.json")
    protocol = result["protocol"]
    assert protocol["arm"] == arm and protocol["seed"] == 0
    assert protocol["config"] == config and protocol["source_sha256"] == rule_hash
    assert protocol["runner_sha256"] == digest(Path(__file__).with_name("intrinsic_scale.py"))
    assert protocol["target"] == result["physical_steps"] == 8_000_000
    assert digest(folder / "policy.pkl") == result["policy_sha256"]
    policy = read_checkpoint(folder / "policy.pkl")
    saved = read_checkpoint(folder / "checkpoint.pkl")
    assert saved["protocol"] == protocol and saved["history"] == result["history"]
    learner = saved["state"].learner
    assert int(saved["state"].env_state.steps.sum()) == result["physical_steps"]
    jax.tree.map(np.testing.assert_array_equal, learner.params, policy)
    assert bool(jax.jit(finite)(learner))
    checked = final_evaluation(jax.device_put(policy), score, 0, "train")
    assert checked == result["independent"]
    assert checked["train"]["episodes"] == 2048 and checked["heldout"]["episodes"] == 1024
    start = result["history"][0]
    assert all(start[k] == 0 for k in ("physical_steps", "updates", "collections", "threshold"))
    return checked, result["history"]


def report(out, previous):
    device = jax.devices()[0]
    assert device.platform == "gpu"
    assert sorted(p.name for p in out.glob("*_seed*") if p.is_dir()) == ["disco103_further_seed0"]
    newcfg, new_rule = verify_rule(out / "discovery", [128, 29, 128])
    oldcfg, old_rule = verify_rule(previous / "discovery", [32, 25, 32])
    # The original checkpoint includes the seed list planned before the user selected seed 0.
    assert set(newcfg) == set(oldcfg)
    assert {k for k in newcfg if k != "seeds" and newcfg[k] != oldcfg[k]} == {
        "meta_streams", "inner_length", "query_length"}
    assert newcfg["meta_seed"] == oldcfg["meta_seed"] == 8501

    published = previous.parent / "disco103_one_box_random_8m" / "disco103_seed0"
    pubcfg = read(published / "result.json")["protocol"]["config"]
    for k in ("task", "dataset_sha256", "actor_streams", "rollout_length", "agent_learning_rate",
              "replay_batch", "replay_capacity", "hidden_size", "evaluation_episodes"):
        assert pubcfg[k] == newcfg[k]

    env, agent = build(newcfg, newcfg["actor_streams"], hybrid=False)
    reset = make_lifetime(env, agent, newcfg["hidden_size"])
    scores = evaluation_fns(agent, newcfg["evaluation_episodes"], newcfg["task"])
    _, start = reset(jax.random.PRNGKey(0))
    raw = {"initial": final_evaluation(start.learner.params, scores, 0, "train")}
    histories = {}
    inputs = [
        ("published", published, "disco103", weight_sha256(), pubcfg),
        ("previous", previous / "disco103_further_seed0", "disco103_further", old_rule["sha256"], oldcfg),
        ("scaled", out / "disco103_further_seed0", "disco103_further", new_rule["sha256"], newcfg),
    ]
    for method, folder, arm, source_hash, config in inputs:
        raw[method], histories[method] = verify_policy(folder, arm, source_hash, config, scores)
        print(f"Verified {method} agent seed 0", flush=True)

    reference = read(previous / "verification.json")["final"]
    assert raw["initial"] == reference["Untrained"]
    assert raw["previous"] == reference["Further-discovered Disco103"]
    assert raw["published"] == reference["Published Disco103 (previous 8M run)"]
    totals = {}
    for method, row in raw.items():
        totals[method] = {
            split: dict(solves=r["solves"], episodes=r["episodes"], percent=100*r["solves"]/r["episodes"])
            for split, r in row.items()
        }
    starts = {method: h[0] for method, h in histories.items()}
    save(out / "verification.json", dict(config=newcfg, evaluated_agent_seeds=[0], device=device.device_kind,
         discovery=dict(previous=old_rule, scaled=new_rule), seeds={0: raw}, final=totals, initial_checkpoints=starts))

    labels = {"initial": "Untrained", "published": "Published Disco103",
              "previous": "32 players · 25 training steps · 32 query steps",
              "scaled": "128 players · 29 training steps · 128 query steps"}
    lines = ["# Further discovery on randomized one-box Sokoban", "",
             "The experiment used one discovery seed (8501) and one fresh-agent seed (0). "
             "Both further-discovery runs started from published Disco103 and used external rewards, "
             "128 lifetimes, 64 meta-updates per lifetime and 10 agent updates per meta-update. "
             "Each frozen rule trained a fresh agent for 8 million physical moves. "
             "Only the scaled agent was newly trained for this comparison.", "",
             "| Rule | Training layouts | Held-out layouts |", "|---|---:|---:|"]
    for method, row in totals.items():
        cells = [f"{row[k]['solves']:,}/{row[k]['episodes']:,} ({row[k]['percent']:.2f}%)"
                 for k in ("train", "heldout")]
        lines.append("| " + " | ".join([labels[method], *cells]) + " |")
    lines += ["", "| Discovery | Physical moves | Meta-updates | Query solves | Updates with zero query solves |",
              "|---|---:|---:|---:|---:|"]
    for method, rule in (("previous", old_rule), ("scaled", new_rule)):
        lines.append(f"| {labels[method]} | {rule['moves']:,} | {rule['meta_updates']:,} | "
                     f"{rule['query_solves']:,.0f} | {rule['zero_query_reward']:,} |")
    lines += ["", "Final evaluation used eight sampled episodes per layout on 256 training and 128 held-out layouts. "
              "All three saved policies reproduced every final evaluation count on the same RTX 4090. "
              "The checkpoint curves use one sampled episode per layout. At zero training moves, "
              f"the previous agent solved {starts['previous']['train']['solves']}/256 training layouts and "
              f"the scaled agent solved {starts['scaled']['train']['solves']}/256. "
              "Both used seed 0. The previous run trained on an RTX 5090 and the scaled run trained on an RTX 4090. "
              "The independent eight-episode untrained evaluation reproduced the archived baseline.", "",
              "![Learning curves](curves.png)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    for ax, split in zip(axes, ("train", "heldout"), strict=True):
        for method, color in (("published", "#505b66"), ("previous", "#1b6796"), ("scaled", "#bc5123")):
            rows = histories[method]
            x = [r["threshold"] / 1e6 for r in rows]
            y = [100 * r[split]["solves"] / r[split]["episodes"] for r in rows]
            ax.plot(x, y, marker="o", ms=3, color=color, label=labels[method])
        ax.set(title="Training layouts" if split == "train" else "Held-out layouts",
               xlabel="Agent training moves (millions)", ylim=(0, None))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Episodes solved (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Randomized one-box Sokoban · agent seed 0 · one evaluation episode per layout")
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    args=parser.parse_args()
    report(args.output,args.previous)
