"""Train one fresh agent to an exact move budget using a frozen Disco update rule."""
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types

from diagnostics.common import finite, save
from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.intrinsic import learning_rollout
from disco_experiments.intrinsic_experiment import (
    DISCOVERY_CONFIG, DISCOVERY_OUTPUT, discovery_move_schedule,
    build, distance, evaluate, evaluation_fns, make_lifetime, make_model, read_checkpoint,
)
from disco_experiments.release_train import atomic_pickle, collect_fn


ARMS = ("disco103", "disco103_further", "hybrid10")
MILESTONES = (0, 25_000, 100_000, 250_000, 500_000, 750_000, 1_000_000)
OUTPUT = ROOT / "results/intrinsic_two_box_minimal_1m"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paths(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown active Sokoban arm: {arm}")
    return DISCOVERY_CONFIG, OUTPUT / "discovery" if arm == "disco103_further" else DISCOVERY_OUTPUT


def finish_collection(env, agent, relabel):
    """Take exactly the remaining moves in a partial collection, including explicit resets."""
    def select_lanes(mask, proposed, current):
        return jax.tree.map(lambda new, old: jnp.where(
            mask.reshape((mask.size,) + (1,) * (new.ndim - 1)), new, old), proposed, current)

    @jax.jit
    def finish(params, key, actor, es, ts, memory, budget):
        def advance(carry):
            key, actor, es, ts, memory, left = carry
            key, action_key, bootstrap_key = jax.random.split(key, 3)
            before, next_actor = agent.actor_step(params, action_key, ts, actor)
            next_es, next_ts = env.step(es, before.actions)
            physical = ~es.last
            accepted = jnp.cumsum(physical.astype(jnp.int32)) <= left
            if relabel is not None:
                after, _ = agent.actor_step(params, bootstrap_key, next_ts, next_actor)
                pair = jax.tree.map(lambda a, b: jnp.stack((a, b)), before, after)
                _, proposed = relabel(types.ActorRollout.from_timestep(pair), memory)
                memory = select_lanes(accepted, proposed, memory)
            return (key, select_lanes(accepted, next_actor, actor),
                    select_lanes(accepted, next_es, es), select_lanes(accepted, next_ts, ts),
                    memory, left - jnp.sum(physical & accepted))
        return jax.lax.while_loop(lambda carry: carry[-1] > 0, advance,
                                  (key, actor, es, ts, memory, budget))[:-1]
    return finish


def final_evaluation(params, eval_fns, seed, train_key="fixed"):
    results = {}
    for index, (name, score) in enumerate(zip((train_key, "heldout"), eval_fns, strict=True)):
        base = jax.random.fold_in(jax.random.PRNGKey(1711900 + index), seed)
        rows = [evaluate(score, params, jax.random.fold_in(base, i)) for i in range(8)]
        solves = sum(r["solves"] for r in rows)
        episodes = sum(r["episodes"] for r in rows)
        external = sum(r["mean_external_return"] * r["episodes"] for r in rows) / episodes
        np.testing.assert_allclose(external, 10 * solves / episodes, atol=1e-5)
        results[name] = dict(solves=solves, episodes=episodes, mean_external_return=external,
                             solves_by_bank=[r["solves"] for r in rows])
    return results


def train(arm, seed, target, directory, discovery, config_path=DISCOVERY_CONFIG):
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError("Run this experiment on a Runpod GPU with JAX_PLATFORMS=cuda")
    _, default_discovery = paths(arm)
    config = json.loads(config_path.read_text())
    task = config.get("task", "fixed_two")
    train_key = "fixed" if task == "fixed_two" else "train"
    hybrid = arm == "hybrid10"
    rule = load_disco103()
    env, agent = build(config, config["actor_streams"], hybrid=hybrid)
    relabel = None
    source_hash = weight_sha256()
    if arm != "disco103":
        discovery = discovery or default_discovery
        manifest = json.loads((discovery / "manifest.json").read_text())
        summary = json.loads((discovery / "discovery.json").read_text())
        discovery_move_schedule(config, summary)
        expected = config["lifetimes"] * config["windows_per_lifetime"]
        core = "intrinsic.py" if hybrid else "disco_further.py"
        if (manifest["config"] != config or manifest["disco103_sha256"] != source_hash
                or manifest["core_sha256"] != digest(Path(__file__).with_name(core))
                or summary["meta_updates"] != expected
                or summary["inner_updates"] != expected * config["inner_steps"]):
            raise ValueError("Discovery checkpoint does not match this arm")
        checkpoint = discovery / "discovery.pkl"
        discovered = read_checkpoint(checkpoint)
        if discovered["lifetimes"] != config["lifetimes"] or len(discovered["history"]) != expected:
            raise ValueError("Incomplete discovery checkpoint")
        source_hash = digest(checkpoint)
        if not hybrid:
            if (manifest["method"] != arm or summary["reward_source"] != "external"
                    or summary["rule_architecture"] != "released_disco103"):
                raise ValueError("The further-discovered rule must use the original network and real rewards")
            new_rule = jax.device_put(discovered["rule"].params)
            if jax.tree.structure(new_rule) != jax.tree.structure(rule):
                raise ValueError("Released Disco103 parameter tree mismatch")
            for a,b in zip(jax.tree.leaves(new_rule),jax.tree.leaves(rule),strict=True):
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError("Released Disco103 parameter shape or dtype mismatch")
            rule = new_rule
    if hybrid:
        models = discovered["models"]
        rule = jax.device_put(models.rule.params)
        reward_params = jax.device_put(models.reward.params)
        network = make_model(agent, config).reward

        @jax.jit
        def relabel(rollout, memory):
            rewards, memory = network.apply(reward_params, rollout, memory)
            return learning_rollout(rollout, rewards), memory

    @jax.jit
    def learn(learner, batch, key):
        new, _, logs = agent.learner_step(key, batch, learner, batch.first_state(time_axis=0),
                                          rule, is_meta_training=False)
        return new, logs["global_update_norm"]

    protocol = dict(arm=arm, seed=seed, target=target, source_sha256=source_hash,
                    config=config, device=device.device_kind, jax=jax.__version__,
                    runner_sha256=digest(Path(__file__)))
    done = directory / "result.json"
    policy_path = directory / "policy.pkl"
    checkpoint = directory / "checkpoint.pkl"
    if done.exists():
        result = json.loads(done.read_text())
        if (result["protocol"] != protocol or result["physical_steps"] != target
                or not checkpoint.exists() or digest(policy_path) != result["policy_sha256"]):
            raise ValueError("Existing run differs from the requested experiment")
        return

    collect = collect_fn(env, agent, config["rollout_length"])
    finish = finish_collection(env, agent, relabel)
    key, state = make_lifetime(env, agent, config["hidden_size"])(jax.random.PRNGKey(seed))
    initial_agent = state.learner.params
    replay = CompactReplay(config["replay_capacity"], 17000 + seed)
    collections = updates = tail_moves = 0
    history = []
    prior_seconds = 0.
    if checkpoint.exists():
        prev = read_checkpoint(checkpoint)
        if prev["protocol"] != protocol:
            raise ValueError("Resume requires the original seed, budget, rule, code and GPU type")
        key, state = jax.device_put((prev["key"], prev["state"]))
        replay, history = prev["replay"], prev["history"]
        collections, updates = prev["collections"], prev["updates"]
        tail_moves, prior_seconds = prev["tail_moves"], prev["seconds"]
    start = time.monotonic()
    def seconds():
        return prior_seconds + time.monotonic() - start

    def save_checkpoint():
        host_key, host_state = jax.device_get((key, state))
        atomic_pickle(checkpoint, dict(protocol=protocol, key=host_key, state=host_state,
                      replay=replay, history=history, collections=collections, updates=updates,
                      tail_moves=tail_moves, seconds=seconds()))

    functions = evaluation_fns(agent, config["evaluation_episodes"], task)
    fixed_key = jax.random.PRNGKey(88000 + seed)
    heldout_key = jax.random.fold_in(fixed_key, 1)
    thresholds = sorted({s for s in config.get("training_evaluate_at", MILESTONES) if s < target} | {target})
    max_moves = config["rollout_length"] * env.batch_size
    moves = int(np.asarray(state.env_state.steps).sum())
    next_save = (moves // 50_000 + 1) * 50_000
    while True:
        if len(history) < len(thresholds) and moves >= thresholds[len(history)]:
            fixed = evaluate(functions[0], state.learner.params, fixed_key)
            heldout = evaluate(functions[1], state.learner.params, heldout_key)
            history.append(dict(threshold=thresholds[len(history)], physical_steps=moves,
                                collections=collections, updates=updates, **{train_key: fixed}, heldout=heldout,
                                training_solves=int(np.asarray(state.env_state.solves).sum())))
            save(directory / "progress.json", history)
        if moves >= next_save or moves == target:
            save_checkpoint()
            print(f"{arm} seed {seed}  {moves:,}/{target:,} moves  {updates:,} updates"
                  f"  {seconds():.1f} seconds", flush=True)
            next_save = (moves // 50_000 + 1) * 50_000
        if moves == target:
            break
        remaining = target - moves
        if remaining >= max_moves:
            key, actor_key, learner_key = jax.random.split(key, 3)
            actor, es, ts, rollout, _, _ = collect(state.learner.params, state.actor,
                                                   state.env_state, state.timestep, actor_key)
            memory = state.reward_memory
            if hybrid:
                rollout, memory = relabel(rollout, memory)
            replay.add(rollout)
            learner = state.learner
            if replay.size >= config["replay_batch"]:
                learner, change = learn(learner, replay.sample(config["replay_batch"]), learner_key)
                if not np.isfinite(float(change)):
                    raise FloatingPointError(f"{arm} seed {seed} update {updates + 1}")
                updates += 1
            collections += 1
            state = state._replace(learner=learner, reward_memory=memory, actor=actor,
                                   env_state=es, timestep=ts)
        else:
            # The final interactions count toward the budget. Replay accepts complete T=28 chunks.
            key, actor, es, ts, memory = finish(state.learner.params, key, state.actor,
                                state.env_state, state.timestep, state.reward_memory, remaining)
            state = state._replace(actor=actor, env_state=es, timestep=ts, reward_memory=memory)
            tail_moves = remaining
        new_moves = int(np.asarray(state.env_state.steps).sum())
        if not moves < new_moves <= target:
            raise RuntimeError(f"Physical move counter jumped from {moves} to {new_moves}")
        moves = new_moves

    warmup = (config["replay_batch"] + env.batch_size - 1) // env.batch_size - 1
    if updates != max(0, collections - warmup) or not bool(jax.jit(finite)(state.learner)):
        raise RuntimeError("Invalid learner cadence or non-finite final state")
    change = float(distance(state.learner.params, initial_agent))
    if updates and (not np.isfinite(change) or change <= 0):
        raise RuntimeError("The fresh agent did not update")
    atomic_pickle(policy_path, jax.device_get(state.learner.params))
    final = final_evaluation(state.learner.params, functions, seed, train_key)
    save(done, dict(protocol=protocol, physical_steps=moves, collections=collections, updates=updates,
                    training_solves=int(np.asarray(state.env_state.solves).sum()),
                    training_episodes=int(np.asarray(state.env_state.episodes).sum()),
                    tail_moves=tail_moves, last_learning_collection_steps=moves-tail_moves,
                    policy_sha256=digest(policy_path), learner_finite=True, parameter_change_l2=change,
                    seconds=seconds(), history=history, independent=final))
    print(f"{arm} seed {seed} complete, {train_key} "
          f"{final[train_key]['solves']}/{final[train_key]['episodes']}, "
          f"held-out {final['heldout']['solves']}/{final['heldout']['episodes']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--config", type=Path, default=DISCOVERY_CONFIG)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    directory = args.output / f"{args.arm}_seed{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.arm, args.seed, args.steps, directory, args.discovery, args.config)
