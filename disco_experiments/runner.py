"""CPU JIT + vmap: independent task, policy and optimizer per lifetime."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from disco_rl import types
from disco_experiments import ROOT
from disco_experiments.agents import create_agent, load_disco103, weight_sha256
from disco_experiments.envs import Gridworld
from disco_experiments.state import TrainState, read_checkpoint


def make_functions(env, rule, rollout_length, chunk_updates=8, learning_rate=3e-4, model_size=32):
    if rule == "random":
        def init(policy_key, task_key):
            s, ts = env.reset(task_key)
            return TrainState((), (), s, ts, policy_key)
        def update(s):
            def step(s, _):
                key, akey = jax.random.split(s.rng)
                action = jax.random.randint(akey, (1,), 0, 4)
                es, ts = env.step(s.env, action)
                return s._replace(env=es, ts=ts, rng=key), None
            return jax.lax.scan(step, s, None, length=rollout_length)[0], jnp.zeros(3)
        agent = None
    else:
        agent = create_agent(env, rule, learning_rate, model_size)
        def init(policy_key, task_key):
            lkey, akey, key = jax.random.split(policy_key, 3)
            es, ts = env.reset(task_key)
            return TrainState(agent.initial_learner_state(lkey), agent.initial_actor_state(akey), es, ts, key)

        def update(s, eta):
            key, rollout_key, bootstrap_key, learn_key = jax.random.split(s.rng, 4)
            def step(carry, step_key):
                es, ts, actor = carry
                actor_ts, actor = agent.actor_step(s.learner.params, step_key, ts, actor)
                es, ts = env.step(es, actor_ts.actions)
                return (es, ts, actor), actor_ts
            (es, ts, actor), rollout_ts = jax.lax.scan(
                step, (s.env, s.ts, s.actor), jax.random.split(rollout_key, rollout_length))
            # Bootstrap inference only: no discarded environment action, no gap
            # between consecutive rollouts. Exactly T physical/reset transitions.
            last, _ = agent.actor_step(s.learner.params, bootstrap_key, ts, actor)
            rollout_ts = jax.tree.map(lambda x, y: jnp.concatenate([x, y[None]], axis=0), rollout_ts, last)
            rollout = types.ActorRollout.from_timestep(rollout_ts)
            learner, actor, log = agent.learner_step(
                rng=learn_key, rollout=rollout, learner_state=s.learner,
                agent_net_state=s.actor, update_rule_params=eta, is_meta_training=False)
            metrics = jnp.stack([log["total_loss"], log["global_gradient_norm"], log["global_update_norm"]])
            # Final lifetime can end mid rollout. Absorbing LAST masks its tail;
            # no subsequent update is allowed to modify a completed learner.
            learner = jax.tree.map(lambda old, new: jnp.where(s.env.episode < env.episodes, new, old), s.learner, learner)
            return TrainState(learner, actor, es, ts, key), metrics

    def chunk(states, eta):
        def body(states, _):
            if rule == "random":
                states, metrics = jax.vmap(update)(states)
            else:
                states, metrics = jax.vmap(update, in_axes=(0, None))(states, eta)
            return states, metrics
        states, metrics = jax.lax.scan(body, states, None, length=chunk_updates)
        return states, jnp.mean(metrics, axis=(0, 1))
    return jax.jit(jax.vmap(init)), jax.jit(chunk), agent


def keys_for(seed, count, stream):
    # Separate policy and environment streams. Task keys match across algorithms.
    base = jax.random.fold_in(jax.random.PRNGKey(seed), stream)
    return jax.random.split(base, count)


def metadata():
    return dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine(),
                jax=jax.__version__, devices=[str(x) for x in jax.devices()],
                memory_gib=psutil.virtual_memory().total / 2**30, logical_cpus=psutil.cpu_count(),
                upstream_commit=subprocess.check_output(["git", "-C", str(ROOT / "vendor/disco_rl"), "rev-parse", "HEAD"], text=True).strip(),
                disco103_sha256=weight_sha256(),
                source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((ROOT / "disco_experiments").glob("*.py"))},
                environment_variables={k: os.environ.get(k) for k in ["JAX_PLATFORMS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "XLA_FLAGS"]})


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def benchmark(args):
    output = {"hardware": metadata(), "measurements": []}
    eta = load_disco103()
    for name in args.envs:
        env = Gridworld(name)
        length = 8 if name == "empty_rooms" else 4
        for lanes in args.lanes:
            print(f"Benchmark {name}: {lanes} independent lifetimes, T={length}", flush=True)
            init, chunk, agent = make_functions(env, "disco", length, args.chunk_updates)
            start = time.perf_counter()
            state = init(keys_for(9090, lanes, 0), keys_for(9090, lanes, 1))
            jax.block_until_ready(state)
            init_sec = time.perf_counter() - start
            start = time.perf_counter()
            state, metrics = chunk(state, eta)
            jax.block_until_ready((state, metrics))
            compile_warm = time.perf_counter() - start
            before = int(state.env.steps.sum())
            start = time.perf_counter()
            for _ in range(args.repeats):
                state, metrics = chunk(state, eta)
            jax.block_until_ready((state, metrics))
            elapsed = time.perf_counter() - start
            transitions = int(state.env.steps.sum()) - before
            measurement = dict(env=name, lanes=lanes, rollout_length=length,
                               chunk_updates=args.chunk_updates, init_seconds=init_sec,
                               compile_and_warm_seconds=compile_warm, steady_seconds=elapsed,
                               physical_steps=transitions, steps_per_second=transitions / elapsed,
                               rss_mib=psutil.Process().memory_info().rss / 2**20,
                               finite=bool(np.isfinite(np.array(metrics)).all()),
                               parameter_count=sum(x.size for x in jax.tree.leaves(state.learner.params)) // lanes)
            output["measurements"].append(measurement)
            save_json(args.output, output)
            print(json.dumps(measurement), flush=True)
            del init, chunk, agent, state
            jax.clear_caches()
    return output


def train(args):
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["config"] != config:
            raise ValueError("Output directory already contains a different experiment config")
    else:
        save_json(manifest_path, dict(config=config, hardware=metadata(),
                  study="Frozen Disco103 transfer: train fresh policies within full 2020 lifetimes; no meta-training",
                  started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    eta = load_disco103()
    per_seed = config["lifetimes_per_seed"]
    lanes = len(config["seeds"]) * per_seed
    policy_keys = jnp.concatenate([keys_for(seed, per_seed, 0) for seed in config["seeds"]])
    task_keys = jnp.concatenate([keys_for(seed, per_seed, 1) for seed in config["seeds"]])
    seed_labels = np.repeat(config["seeds"], per_seed)
    task_labels = np.tile(np.arange(per_seed), len(config["seeds"]))
    for name in config["environments"]:
        env = Gridworld(name)
        length = 8 if name == "empty_rooms" else 4
        for rule in config["algorithms"]:
            path = output / f"{name}__{rule}"
            if path.with_suffix(".json").exists():
                print(f"Already complete: {path.name}", flush=True)
                continue
            init, chunk, agent = make_functions(env, rule, length, config["chunk_updates"],
                                               config["learning_rate"], config["model_size"])
            start = time.perf_counter()
            states = init(policy_keys, task_keys)
            jax.block_until_ready(states)
            initial_params = None if rule == "random" else jax.device_get(states.learner.params)
            ckpt = path.with_suffix(".checkpoint.pkl")
            prior_seconds, calls = 0., 0
            if ckpt.exists():
                payload = read_checkpoint(ckpt)  # Only this project's OWN checkpoint.
                if payload["config"] != config:
                    raise ValueError("Checkpoint config mismatch")
                states = jax.device_put(payload["states"])
                prior_seconds = payload["elapsed_seconds"]
                calls = payload["calls"]
            last_status = time.perf_counter()
            print(f"Train {name} {rule}: {lanes} independent lifetimes x {env.episodes} episodes", flush=True)
            while int(states.env.episode.min()) < env.episodes:
                states, metrics = chunk(states, eta)
                jax.block_until_ready(metrics)
                calls += 1
                if not np.isfinite(np.asarray(metrics)).all():
                    raise FloatingPointError(f"Non-finite learner metrics in {path.name}")
                if time.perf_counter() - last_status > 25:
                    elapsed = prior_seconds + time.perf_counter() - start
                    print(f"  {path.name}: episodes {np.asarray(states.env.episode).tolist()}, steps={int(states.env.steps.sum())}, elapsed={elapsed:.1f}s, RSS={psutil.Process().memory_info().rss/2**20:.0f}MiB", flush=True)
                    with ckpt.with_suffix(".tmp").open("wb") as f:
                        pickle.dump(dict(config=config, states=jax.device_get(states),
                                         elapsed_seconds=elapsed, calls=calls), f)
                    ckpt.with_suffix(".tmp").replace(ckpt)
                    last_status = time.perf_counter()
            host = jax.device_get(states)
            elapsed = prior_seconds + time.perf_counter() - start
            delta = 0. if initial_params is None else float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(jax.tree.leaves(host.learner.params), jax.tree.leaves(initial_params)))))
            np.savez_compressed(path.with_suffix(".npz"), returns=host.env.returns,
                                lengths=host.env.lengths, choices=host.env.choices,
                                values=host.env.values, goals=host.env.goal,
                                visited=host.env.visited, physical_steps=host.env.steps,
                                seed=seed_labels, task_index=task_labels)
            if rule != "random":
                with path.with_suffix(".final.pkl").open("wb") as f:
                    pickle.dump(dict(config=config, states=host), f)
            save_json(path.with_suffix(".json"), dict(env=name, algorithm=rule,
                      lifetimes=lanes, episodes_per_lifetime=env.episodes,
                      physical_steps=int(host.env.steps.sum()), wall_seconds=elapsed,
                      rss_mib=psutil.Process().memory_info().rss / 2**20,
                      parameter_change_l2=delta, final_metrics=np.asarray(metrics).tolist(),
                      mean_lifetime_return=float(host.env.returns.sum(axis=1).mean()),
                      full_lifetimes_complete=bool(np.all(host.env.episode == env.episodes))))
            ckpt.unlink(missing_ok=True)
            print(f"Finished {path.name}: lifetime return={host.env.returns.sum(axis=1).mean():.3f}, seconds={elapsed:.1f}", flush=True)
            del init, chunk, agent, states, host, initial_params
            jax.clear_caches()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--envs", nargs="+", default=["random_abc", "empty_rooms"])
    b.add_argument("--lanes", nargs="+", type=int, default=[1, 4])
    b.add_argument("--chunk-updates", type=int, default=8)
    b.add_argument("--repeats", type=int, default=4)
    b.add_argument("--output", default="results/benchmark.json")
    b.set_defaults(func=benchmark)
    t = sub.add_parser("train")
    t.add_argument("--config", default="configs/m1_pilot.json")
    t.add_argument("--output", default="results/pilot")
    t.set_defaults(func=train)
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
