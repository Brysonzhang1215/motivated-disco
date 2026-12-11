"""Discover intrinsic rewards on Sokoban and compare fresh Disco learners."""
import argparse
import fcntl
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import agent as official, types

from diagnostics.common import evaluator, save
from diagnostics.env import DiagnosticEnv, boards_for, dataset_for
from disco_experiments import ROOT, frozen_intrinsic
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.baseline_pipeline import RULE_SHA
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.intrinsic import (
    ContextDiscoRule, IntrinsicDisco, Lifetime, learning_rollout, zero_memory,
)
from disco_experiments.release_train import atomic_pickle, collect_fn


DISCOVERY_CONFIG = ROOT / "configs/intrinsic_two_box_minimal.json"
DISCOVERY_OUTPUT = ROOT / "results/intrinsic_two_box_minimal"
ONE_BOX_CONFIG = ROOT / "configs/intrinsic_one_box.json"


def uses_frozen_rule(config):
    return (config.get("task") in ("fixed_one", "randomized_one")
            or config.get("intrinsic_rule") == "frozen_disco103")


def discovery_move_schedule(config, summary):
    """Check the recorded actions against the collection that produced them."""
    rounds = config["lifetimes"] * config["windows_per_lifetime"]
    max_moves = config["meta_streams"] * (
        config["inner_length"] * config["inner_steps"] + config["query_length"])
    history = summary["history"]
    if (len(history) != rounds or summary["meta_updates"] != rounds
            or summary["lifetimes"] != config["lifetimes"]
            or summary["inner_updates"] != rounds * config["inner_steps"]):
        raise ValueError("Incomplete discovery schedule")
    moves = []
    for index, row in enumerate(history):
        count = int(row["steps"])
        lifetime, window = divmod(index, config["windows_per_lifetime"])
        if (count != row["steps"] or not 0 < count <= max_moves
                or (row["lifetime"], row["window"]) != (lifetime, window)):
            raise ValueError(f"Invalid discovery round {index}")
        moves.append(count)
    if sum(moves) != summary["physical_steps"]:
        raise ValueError("Discovery move total differs from its recorded rounds")
    return moves


def build(config, streams, *, hybrid):
    if config.get("dataset_sha256"):
        dataset = dataset_for(config.get("task", "randomized_two"))
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != config["dataset_sha256"]:
            raise ValueError("Randomized Sokoban dataset differs from the configured split")
    train, _, boxes = boards_for(config.get("task", "fixed_two"))
    env = DiagnosticEnv(train, streams, num_boxes=boxes)
    settings = official.get_settings_disco()
    settings.learning_rate = config["agent_learning_rate"]
    agent = official.Agent(agent_settings=settings, batch_axis_name=None,
                           single_observation_spec=env.single_observation_spec(),
                           single_action_spec=env.single_action_spec())
    if hybrid and not uses_frozen_rule(config):
        agent.update_rule = ContextDiscoRule(
            settings.update_rule, agent.single_observation_spec["observation"],
            int(agent.single_action_spec.maximum) + 1)
    return env, agent


def make_lifetime(env, agent, width):
    @jax.jit
    def start(key):
        rng, learner_key, actor_key, env_key = jax.random.split(key, 4)
        es, ts = env.reset(env_key)
        memory = zero_memory(env.batch_size, width)
        return rng, Lifetime(agent.initial_learner_state(learner_key), memory, memory,
                             es, ts, agent.initial_actor_state(actor_key))
    return start


def make_model(agent, c):
    if uses_frozen_rule(c):
        return frozen_intrinsic.FrozenIntrinsicDisco(
            agent, c["hidden_size"], c["reward_learning_rate"], c["lifetime_learning_rate"],
            c["lifetime_discount"])
    return IntrinsicDisco(agent, c["hidden_size"], c["rule_learning_rate"],
                          c["reward_learning_rate"], c["critic_learning_rate"],
                          c["lifetime_discount"], c["outer_discount"])


def dummy_rollout(env):
    spec = env.single_observation_spec()["observation"]
    shape = (2, env.batch_size)
    return types.ActorRollout(
        observations={"observation": jnp.zeros((*shape, *spec.shape), spec.dtype)},
        actions=jnp.zeros(shape, jnp.int32), discounts=jnp.ones(shape, bool),
        rewards=jnp.zeros(shape), states={}, agent_outs={},
        logits=jnp.zeros((*shape, int(env.single_action_spec().maximum) + 1)))


@jax.jit
def distance(new, old):
    return optax.global_norm(jax.tree.map(jnp.subtract, new, old))


def finite_metrics(metrics):
    scalars = {name: float(value) for name, value in jax.device_get(metrics).items()}
    if not all(np.isfinite(value) for value in scalars.values()):
        raise FloatingPointError(f"Non-finite training metric: {scalars}")
    return scalars


def read_checkpoint(path):
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)  # Only saved project checkpoints.
    manifest_path = path.with_name("manifest.json")
    if path.name == "discovery.pkl" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        frozen = manifest.get("intrinsic_rule") == "frozen_disco103"
        if frozen or ("models" in checkpoint and uses_frozen_rule(manifest.get("config", {}))):
            if (manifest.get("intrinsic_rule") != "frozen_disco103"
                    or manifest.get("disco103_sha256") != RULE_SHA or weight_sha256() != RULE_SHA):
                raise ValueError("Expected discovery with the published frozen Disco103 rule")
            if checkpoint.get("config") != manifest["config"]:
                raise ValueError("Intrinsic discovery checkpoint and manifest settings differ")
            frozen_intrinsic.verify_frozen_rule(checkpoint.get("models"), load_disco103())
    return checkpoint


def discover(config, out, released):
    path = out / "discovery.pkl"
    report_path = out / "discovery.json"
    frozen = uses_frozen_rule(config)
    if report_path.exists() and path.exists():
        if frozen:
            saved = read_checkpoint(path)
            summary = json.loads(report_path.read_text())
            discovery_move_schedule(config, summary)
            if saved["lifetimes"] != config["lifetimes"] or saved["history"] != summary["history"]:
                raise ValueError("Completed intrinsic discovery and checkpoint disagree")
        return
    start = time.perf_counter()
    env, agent = build(config, config["meta_streams"], hybrid=True)
    model = make_model(agent, config)
    reset = make_lifetime(env, agent, model.width)
    key = jax.random.PRNGKey(config["meta_seed"])
    initial = jax.jit(model.initialize)(key, dummy_rollout(env), released)
    models = initial
    rows = []
    elapsed = 0.0
    completed = 0
    checkpoint_settings = dict(config=config) if frozen else {}
    if path.exists():
        previous = read_checkpoint(path)
        completed, rows, elapsed = previous["lifetimes"], previous["history"], previous["seconds"]
        if not 0 <= completed <= config["lifetimes"] or len(rows) != completed * config["windows_per_lifetime"]:
            raise ValueError("Discovery checkpoint does not end on a complete lifetime")
        models = jax.device_put(previous["models"])
    inner = config["inner_length"]
    support = collect_fn(env, agent, inner * config["inner_steps"])
    query = collect_fn(env, agent, config["query_length"])
    step = model.meta_step(support, query, inner)
    for index in range(completed, config["lifetimes"]):
        rng, state = reset(jax.random.fold_in(key, index + 1))
        initial_agent = state.learner.params
        for window in range(config["windows_per_lifetime"]):
            rng, sample_key = jax.random.split(rng)
            models, state, metrics = step(models, state, sample_key,
                                          window + 1 == config["windows_per_lifetime"])
            rows.append(dict(lifetime=index, window=window, **finite_metrics(metrics)))
        rows[-1]["lifetime_agent_change"] = float(distance(state.learner.params, initial_agent))
        seconds = elapsed + time.perf_counter() - start
        atomic_pickle(path, dict(models=jax.device_get(models), lifetimes=index + 1,
                                 history=rows, seconds=seconds, **checkpoint_settings))
        print(f"Discovery lifetime {index + 1}/{config['lifetimes']}, "
              f"{int(sum(r['steps'] for r in rows))} moves, "
              f"{sum(r['query_external'] for r in rows):.0f} external query return, "
              f"{seconds:.1f} seconds", flush=True)
    groups = {"intrinsic_reward": (models.reward, initial.reward),
              "lifetime_value": (models.lifetime, initial.lifetime)}
    grad_names = ("reward_grad", "lifetime_grad")
    if frozen:
        frozen_intrinsic.verify_frozen_rule(models, released)
    else:
        groups.update(disco_rule=(models.rule, initial.rule), outer_critic=(models.critic, initial.critic))
        grad_names += ("rule_grad", "forward_lstm_grad", "backward_lstm_grad", "critic_grad")
    changes = {name: float(distance(new.params, old.params)) for name, (new, old) in groups.items()}
    grad_ranges = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in grad_names}
    if not all(np.isfinite(v) and v > 0 for v in changes.values()) or not all(
            high > 0 for _, high in grad_ranges.values()):
        raise RuntimeError("A meta-training component did not update")
    extra = {}
    if frozen:
        changes["disco_rule"] = float(distance(models.rule.params, released))
        extra["windows_without_query_solves"] = sum(r["query_external"] == 0 for r in rows)
    save(report_path, dict(
        lifetimes=config["lifetimes"], meta_updates=len(rows), inner_updates=len(rows)*config["inner_steps"],
        physical_steps=int(sum(r["steps"] for r in rows)),
        external_return=sum(r["external"] for r in rows),
        query_external_return=sum(r["query_external"] for r in rows),
        param_change_l2=changes, gradient_norm_ranges=grad_ranges,
        lifetime_agent_change_l2=[r["lifetime_agent_change"] for r in rows if "lifetime_agent_change" in r],
        seconds=elapsed + time.perf_counter() - start, history=rows, **extra))


def evaluation_fns(agent, episodes, task="fixed_two"):
    train, heldout, boxes = boards_for(task)
    if task.startswith("fixed_"):
        _, heldout, _ = boards_for("randomized_one" if boxes == 1 else "randomized_two")
    def policy(params, observations):
        return agent._network.one_step(params, {}, observations, None)[0]["logits"]
    repeats = episodes if task.startswith("fixed_") else 1
    return evaluator(train, boxes, policy, repeats=repeats), evaluator(heldout, boxes, policy)


def evaluate(function, params, key):
    result = function(params, key)
    rate, episodes, external_return = jax.device_get(
        (result["success_rate"], result["episodes"], result["external_return"]))
    return dict(solves=round(float(rate) * int(episodes)), episodes=int(episodes),
                mean_external_return=float(external_return))


def transfer(config, out, released, control_root):
    models = jax.device_put(read_checkpoint(out / "discovery.pkl")["models"])
    methods = ("hybrid", "disco103") if control_root == out else ("hybrid",)
    for method in methods:
        hybrid = method == "hybrid"
        env, agent = build(config, config["actor_streams"], hybrid=hybrid)
        reset = make_lifetime(env, agent, config["hidden_size"])
        rule = models.rule.params if hybrid else released
        collector = collect_fn(env, agent, config["rollout_length"])
        fixed_eval, heldout_eval = evaluation_fns(agent, config["evaluation_episodes"])
        if hybrid:
            reward_network = make_model(agent, config).reward
            @jax.jit
            def relabel(rollout, memory):
                rewards, memory = reward_network.apply(models.reward.params, rollout, memory)
                return learning_rollout(rollout, rewards), memory

        @jax.jit
        def learn(learner, batch, rng):
            learner, _, logs = agent.learner_step(
                rng, batch, learner, batch.first_state(time_axis=0), rule, is_meta_training=False)
            return learner, logs["global_update_norm"]

        for seed in config["seeds"]:
            path = out / f"{method}_seed{seed}"
            path.mkdir(exist_ok=True)
            if (path / "result.json").exists() and (path / "policy.pkl").exists():
                continue
            start = time.perf_counter()
            key, state = reset(jax.random.PRNGKey(seed))
            learner, memory, actor, es, ts = (state.learner, state.reward_memory, state.actor,
                                              state.env_state, state.timestep)
            initial_agent = learner.params
            replay = CompactReplay(config["replay_capacity"], 17000 + seed)
            eval_key = jax.random.PRNGKey(88000 + seed)
            updates = 0
            rows = []
            train_seconds = 0.0
            for iteration in range(config["collections"] + 1):
                if iteration:
                    tick = time.perf_counter()
                    key, ckey, lkey = jax.random.split(key, 3)
                    actor, es, ts, rollout, _, _ = collector(learner.params, actor, es, ts, ckey)
                    if hybrid:
                        # Advance the generator once on chronological online experience.
                        # Replay stores generated rewards together with their original transitions.
                        rollout, memory = relabel(rollout, memory)
                    replay.add(rollout)
                    if replay.size >= config["replay_batch"]:
                        learner, delta = learn(learner, replay.sample(config["replay_batch"]), lkey)
                        if not np.isfinite(float(delta)):
                            raise FloatingPointError(f"{method} seed {seed} update {updates + 1}")
                        updates += 1
                    train_seconds += time.perf_counter() - tick
                if iteration in config["evaluate_at"]:
                    fixed = evaluate(fixed_eval, learner.params, eval_key)
                    row = dict(collections=iteration, physical_steps=int(es.steps.sum()), updates=updates,
                               fixed=fixed, training_solves=int(es.solves.sum()))
                    if iteration in (0, config["collections"]):
                        row["heldout"] = evaluate(heldout_eval, learner.params, jax.random.fold_in(eval_key, 1))
                    rows.append(row)
                    save(path / "progress.json", rows)
                    print(f"{method} seed {seed} collection {iteration}, "
                          f"fixed solves {fixed['solves']}/{fixed['episodes']}", flush=True)
            delta = float(distance(learner.params, initial_agent))
            if not np.isfinite(delta) or delta == 0:
                raise RuntimeError("The fresh agent did not update")
            atomic_pickle(path / "policy.pkl", jax.device_get(learner.params))
            save(path / "result.json", dict(method=method, seed=seed, history=rows,
                 parameter_change_l2=delta, training_seconds=train_seconds, seconds=time.perf_counter()-start))


def independent_evaluation(config, out, control_root):
    """Paired fresh action draws for the saved policies, after training is complete."""
    env, agent = build(config, config["actor_streams"], hybrid=False)
    fixed, heldout = evaluation_fns(agent, config["evaluation_episodes"])
    reset = make_lifetime(env, agent, config["hidden_size"])
    banks = 8
    rows = []
    for seed in config["seeds"]:
        _, state = reset(jax.random.PRNGKey(seed))
        paths = {"hybrid": out / f"hybrid_seed{seed}" / "policy.pkl",
                 "disco103": control_root / f"disco103_seed{seed}" / "policy.pkl"}
        params = {k: jax.device_put(read_checkpoint(p)) for k, p in paths.items()}
        params["initial"] = state.learner.params
        row = dict(seed=seed, policy_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                             for k, p in paths.items()})
        for index, (task, score) in enumerate((("fixed", fixed), ("heldout", heldout))):
            base = jax.random.fold_in(jax.random.PRNGKey(1711900 + index), seed)
            rngs = [jax.random.fold_in(base, i) for i in range(banks)]
            row[task] = {}
            for name, theta in params.items():
                samples = [evaluate(score, theta, key) for key in rngs]
                solves = sum(s["solves"] for s in samples)
                episodes = sum(s["episodes"] for s in samples)
                mean_return = float(np.mean([s["mean_external_return"] for s in samples]))
                np.testing.assert_allclose(mean_return, 10 * solves / episodes, atol=1e-5)
                row[task][name] = dict(solves=solves, episodes=episodes, mean_external_return=mean_return,
                                       solves_by_bank=[s["solves"] for s in samples])
        rows.append(row)
    save(out / "independent_evaluation.json", dict(seed_base=1711900, banks=banks, rows=rows))
    return rows


def measure_rewards(config, out):
    """Score the same real transitions with the learned generator and with its external input zeroed."""
    env, agent = build(config, 16, hybrid=False)
    rng, state = make_lifetime(env, agent, config["hidden_size"])(jax.random.PRNGKey(709113))
    generator = make_model(agent, config).reward
    weights = jax.device_put(read_checkpoint(out / "discovery.pkl")["models"].reward.params)
    collect = collect_fn(env, agent, 32)

    @jax.jit
    def observe(carry, key):
        env_state, timestep, actor, memory, zeroed_memory = carry
        actor, env_state, timestep, data, _, _ = collect(state.learner.params, actor, env_state, timestep, key)
        intrinsic, memory = generator.apply(weights, data, memory)
        zeroed = data.replace(rewards=jnp.zeros_like(data.rewards))
        counterfactual, zeroed_memory = generator.apply(weights, zeroed, zeroed_memory)
        records = (data.discounts[:-1], data.discounts[1:], data.rewards[1:], intrinsic, counterfactual)
        return (env_state, timestep, actor, memory, zeroed_memory), records

    carry = (state.env_state, state.timestep, state.actor, state.reward_memory, state.reward_memory)
    records = []
    for key in jax.random.split(rng, 32):
        carry, values = observe(carry, key)
        records.append(jax.device_get(values))
    valid, continues, external, intrinsic, zeroed = [np.concatenate(v) for v in zip(*records, strict=True)]
    masks = {"ordinary_move": valid & continues, "solve": valid & (external > 0),
             "timeout": valid & ~continues & (external == 0)}
    counts = {}
    for name, mask in masks.items():
        actual = intrinsic[mask].astype(np.float64)
        counts[name] = dict(count=int(mask.sum()))
        if actual.size:
            counts[name].update(mean=float(actual.mean()), sd=float(actual.std()),
                                mean_abs_change_with_zero_external=float(np.abs(actual - zeroed[mask]).mean()))
    save(out / "reward_probe.json", dict(seed=709113, physical_steps=int(valid.sum()), groups=counts,
         protocol="Identical trajectories of a separate untrained actor on the fixed puzzle. "
                  "The counterfactual zeroes all external inputs to the frozen generator."))
    return counts


def plot_comparison(out, control_root):
    """Show the independent policy seeds as well as their mean on a common scale."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    evaluation = json.loads((out / "independent_evaluation.json").read_text())
    rows = evaluation["rows"]
    series = [("Initial", rows, "initial"), ("Disco103", rows, "disco103")]
    hybrid_name = "Hybrid"
    if control_root != out and (control_root / "independent_evaluation.json").is_file():
        earlier = json.loads((control_root / "independent_evaluation.json").read_text())
        if (earlier["seed_base"], earlier["banks"], [r["seed"] for r in earlier["rows"]]) == (
                evaluation["seed_base"], evaluation["banks"], [r["seed"] for r in rows]):
            pilot_updates = json.loads((control_root / "discovery.json").read_text())["meta_updates"]
            updates = json.loads((out / "discovery.json").read_text())["meta_updates"]
            series.append((f"Hybrid\n{pilot_updates:,} updates", earlier["rows"], "hybrid"))
            hybrid_name = f"Hybrid\n{updates:,} updates"
    series.append((hybrid_name, rows, "hybrid"))
    figure = Figure(figsize=(8.5, 3.6), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    colors = ("#176b72", "#b76a2e", "#655794")
    for axis, task, title in zip(axes, ("fixed", "heldout"), ("Fixed training puzzle", "128 held-out puzzles")):
        rates = np.array([[100 * r[task][key]["solves"] / r[task][key]["episodes"] for r in records]
                          for _, records, key in series])
        for index, row in enumerate(rows):
            axis.plot(rates[:, index], marker="o", markersize=4, linewidth=1.1, alpha=.8,
                      color=colors[index % len(colors)], label=f"Seed {row['seed']}")
        axis.plot(rates.mean(axis=1), color="#182b38", marker="D", markersize=4, linewidth=2.2, label="Mean")
        axis.set_xticks(range(len(series)), [name for name, _, _ in series])
        axis.tick_params(axis="x", labelsize=9)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Episodes solved (%)")
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    figure.suptitle("Paired two-box Sokoban evaluations", fontweight="bold")
    figure.savefig(out / "comparison.png", dpi=170)


def report(config, out, control_root):
    discovery = json.loads((out / "discovery.json").read_text())
    results = {method: [json.loads((folder / f"{method}_seed{seed}" / "result.json").read_text())
                        for seed in config["seeds"]]
               for method, folder in (("hybrid", out), ("disco103", control_root))}
    pairs = []
    for hybrid, original in zip(results["hybrid"], results["disco103"], strict=True):
        first, control = hybrid["history"][0], original["history"][0]
        if first != control:
            raise AssertionError("Paired initial evaluations differ")
        new, old = hybrid["history"][-1], original["history"][-1]
        if new["updates"] != old["updates"] or new["collections"] != old["collections"]:
            raise AssertionError("Paired training budgets differ")
        pairs.append(dict(seed=hybrid["seed"], hybrid=new, disco103=old, initial=first))
    confirmed = independent_evaluation(config, out, control_root)
    rewards = measure_rewards(config, out)
    save(out / "comparison.json", dict(pairs=pairs, confirmed=confirmed, control_directory=control_root.name,
        control_path=os.path.relpath(control_root, out),
        discovery_steps=discovery["physical_steps"],
        discovery_seconds=discovery["seconds"], training_seconds={
            k:sum(r["training_seconds"] for r in group) for k,group in results.items()}))
    lines = ["# Learned intrinsic rewards and Disco103 on two-box Sokoban", "",
        "The hybrid learned its reward and rule on the original fixed puzzle. For the comparison, "
        "both rules trained fresh policies on that puzzle. Scores count sampled episodes solved "
        "within 120 moves using the environment's +10 completion reward.", "",
        "| Seed | Initial fixed | Hybrid fixed | Disco103 fixed | Initial held-out | Hybrid held-out | Disco103 held-out |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    def fraction(record):
        return f"{record['solves']}/{record['episodes']}"
    for row in confirmed:
        scores = [fraction(row[board][k]) for board in ("fixed", "heldout") for k in ("initial", "hybrid", "disco103")]
        lines.append(f"| {row['seed']} | " + " | ".join(scores) + " |")
    totals = []
    for board in ("fixed", "heldout"):
        for name in ("initial", "hybrid", "disco103"):
            solves = sum(row[board][name]["solves"] for row in confirmed)
            episodes = sum(row[board][name]["episodes"] for row in confirmed)
            totals.append(f"{solves}/{episodes} ({100*solves/episodes:.1f}%)")
    lines.append("| **All** | " + " | ".join(totals) + " |")
    lines += ["", "![Paired solve rates by training seed](comparison.png)"]
    lines += ["", "Fixed-board evaluations repeat the training puzzle. Held-out evaluation uses one "
        "episode on each of 128 distinct validation layouts per bank. The table uses eight fresh "
        "action-sampling banks per seed. All arms share initial policy seeds, "
        "sampling keys, agent optimizer, replay schedule and evaluation keys.", "",
        f"Discovery used {discovery['lifetimes']} fresh lifetimes, {discovery['meta_updates']} meta-updates, "
        f"{discovery['physical_steps']:,} physical actions and {discovery['seconds']:.1f} seconds. "
        f"The post-update query trajectories contained {round(discovery['query_external_return']/10)} completions. "
        "Disco103 supplied the initial rule. The intrinsic and lifetime LSTMs and outer critic started "
        f"from random weights. Each meta-gradient covered {config['inner_steps']} agent updates, each using "
        f"{config['meta_streams']} trajectories of {config['inner_length']} transitions. "
        "A subsequent rollout supplied separate intrinsic and external advantages.", "",
        f"Each transfer run used {pairs[0]['hybrid']['updates']} agent updates and "
        f"{config['collections'] * config['actor_streams'] * config['rollout_length']:,} environment slots. "
        "Reset slots consume no physical action. Both the generator and the hybrid rule were frozen "
        "during transfer. The external-reward control used the released frozen Disco103 rule.", "",
        "The comparison covers one independently discovered rule and the listed fresh policy seeds. "
        "It measures early learning at this budget. Historical long-run checkpoints used more training.", "",
        "### Generated rewards on fixed reference trajectories", "",
        "| Transition | Count | Mean intrinsic reward | Standard deviation |",
        "|---|---:|---:|---:|"]
    for name, group in rewards.items():
        if group["count"]:
            lines.append(f"| {name.replace('_', ' ')} | {group['count']} | {group['mean']:.4f} | {group['sd']:.4f} |")
    lines += ["", "The reference actor used fresh random policy weights. The generator carried its memory "
        "across episodes. These measurements describe scalar rewards produced on the sampled transitions.", "",
        "[Per-seed results and measured costs](comparison.json) · [Discovery gradients and parameter changes](discovery.json) "
        "· [Independent evaluation and policy hashes](independent_evaluation.json) · [Reward measurements](reward_probe.json)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    plot_comparison(out, control_root)


def matched_control(config, out, source):
    summary = out / "comparison.json"
    if source is None and summary.is_file():
        previous = json.loads(summary.read_text())
        if "control_path" in previous:
            source = out / previous["control_path"]
        elif "control_directory" in previous:
            source = out.parent / previous["control_directory"]
    if source is None or source.resolve() == out.resolve():
        return out
    record = json.loads((source / "manifest.json").read_text())
    fields = ("seeds", "agent_learning_rate", "actor_streams", "rollout_length", "replay_batch",
              "replay_capacity", "collections", "evaluate_at", "evaluation_episodes")
    if (any(config[k] != record["config"][k] for k in fields) or
        record["disco103_sha256"] != weight_sha256() or record["task"] != "fixed_two_sparse_original_start"):
        raise ValueError("Control task, weights or transfer protocol differ")
    for seed in config["seeds"]:
        for name in ("result.json", "policy.pkl"):
            if not (source / f"disco103_seed{seed}" / name).is_file():
                raise ValueError(f"Missing completed control for seed {seed}")
    return source


def compare_frozen(config, out, phase, control_from):
    """Use the same exact-move trainer and evaluation banks as the one-box control."""
    from disco_experiments.intrinsic_scale import digest, train

    config_path = out / "source/config.json"
    sources = {"disco103": control_from or out, "hybrid10": out}
    target = config["training_steps"]
    scores = {}
    for arm, source in sources.items():
        external_control = source.resolve() != out.resolve()
        expected_hash = weight_sha256() if arm == "disco103" else digest(out / "discovery.pkl")
        scores[arm] = {}
        for seed in config["seeds"]:
            directory = source / f"{arm}_seed{seed}"
            if phase != "report" and not external_control:
                directory.mkdir(exist_ok=True)
                with (directory / ".lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    train(arm, seed, target, directory, out, config_path)
            result = json.loads((directory / "result.json").read_text())
            protocol = result["protocol"]
            # A reused control can have different discovery settings.
            fields = ("task", "dataset_sha256", "agent_learning_rate", "actor_streams",
                      "rollout_length", "replay_batch", "replay_capacity", "evaluation_episodes")
            if (protocol["arm"] != arm or protocol["seed"] != seed or protocol["target"] != target
                    or result["physical_steps"] != target or protocol["source_sha256"] != expected_hash
                    or any(protocol["config"].get(k) != config.get(k) for k in fields)
                    or (not external_control and protocol["config"] != config)
                    or digest(directory / "policy.pkl") != result["policy_sha256"]):
                raise ValueError(f"Incompatible {arm} result for seed {seed}")
            scores[arm][seed] = result["independent"]
    save(out / "comparison.json", dict(intrinsic_rule="frozen_disco103", steps_per_agent=target,
         control_path=os.path.relpath(sources["disco103"], out), scores=scores))


def run(config, out, phase, control_from=None):
    frozen = uses_frozen_rule(config)
    if config["inner_steps"] < 2 or config["windows_per_lifetime"] < 1 or config["lifetimes"] < 1:
        raise ValueError("Use at least two inner updates and positive lifetime lengths")
    if frozen:
        if jax.devices()[0].platform != "gpu":
            raise RuntimeError("Run frozen Disco103 discovery and agent training on a Runpod GPU")
        if weight_sha256() != RULE_SHA:
            raise ValueError("Released Disco103 weight checksum mismatch")
    elif (config["evaluate_at"] != sorted(set(config["evaluate_at"])) or
          config["evaluate_at"][0] != 0 or config["evaluate_at"][-1] != config["collections"]):
        raise ValueError("Evaluation schedule must include the initial and final policies")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "manifest.json"
        settings = dict(config=config, disco103_sha256=weight_sha256(), jax=jax.__version__,
                        devices=[str(x) for x in jax.devices()],
                        task=("fixed_two_sparse_original_start" if config.get("task", "fixed_two") == "fixed_two"
                              else config["task"] + "_sparse_random_start"),
                        core_sha256=hashlib.sha256((Path(__file__).with_name("intrinsic.py")).read_bytes()).hexdigest())
        source_files = [Path(__file__), Path(__file__).with_name("intrinsic.py")]
        if frozen:
            source_files.append(Path(frozen_intrinsic.__file__))
            settings.update(intrinsic_rule="frozen_disco103",
                            trainable_outer_networks=["intrinsic_reward", "lifetime_value"],
                            frozen_core_sha256=hashlib.sha256(source_files[-1].read_bytes()).hexdigest())
        if manifest.exists():
            stored = json.loads(manifest.read_text())
            if any(stored.get(k) != v for k, v in settings.items() if k != "core_sha256"):
                raise ValueError("Output directory belongs to a different experiment")
            if stored["core_sha256"] != settings["core_sha256"] and phase != "report":
                if not (out / "comparison.json").exists():
                    raise ValueError("Partial run has a different training implementation")
                print(f"Completed run uses archived training source in {out}.", flush=True)
                return
        else:
            if phase == "report":
                raise ValueError("No saved experiment to evaluate")
            if frozen and any((out / f"discovery.{ext}").exists() for ext in ("pkl", "json")):
                raise ValueError("Existing intrinsic discovery is missing its manifest")
            source = out / "source"
            source.mkdir(exist_ok=True)
            for file in source_files:
                (source / file.name).write_bytes(file.read_bytes())
            if frozen:
                save(source / "config.json", config)
            save(manifest, settings)
        released = load_disco103()
        if phase in ("all", "discover"):
            discover(config, out, released)
        if phase in ("all", "compare", "report"):
            if not (out / "discovery.json").is_file():
                raise ValueError("Complete the discovery phase first")
            if frozen:
                if control_from is None and (out / "comparison.json").is_file():
                    control_from = out / json.loads((out / "comparison.json").read_text())["control_path"]
                compare_frozen(config, out, phase, control_from)
                return
            control_root = matched_control(config, out, control_from)
            if phase != "report":
                transfer(config, out, released, control_root)
            report(config, out, control_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ONE_BOX_CONFIG)
    parser.add_argument("--output", type=Path, help="Defaults to results/<config name>.")
    parser.add_argument("--phase", choices=("all", "discover", "compare", "report"),
                        help="Defaults to discovery for frozen Disco103.")
    parser.add_argument("--control-from", type=Path, help="Reuse a completed Disco103 control with matching transfer settings.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output or ROOT / "results" / args.config.stem
    run(config, output, args.phase or ("discover" if uses_frozen_rule(config) else "all"), args.control_from)
