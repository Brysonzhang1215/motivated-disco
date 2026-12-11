"""Paired rule-discovery and frozen-rule controls on eight-by-eight Catch."""
import argparse
import json
from pathlib import Path

import dm_env
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official, types
from disco_rl.environments.jittable_envs import CatchJittableEnvironment, get_config_catch
from disco_rl.environments.wrappers.batched_jittable_env import EnvState
from diagnostics.common import save
from disco_experiments import ROOT
from disco_experiments.agents import load_disco103
from disco_experiments.intrinsic import (
    ContextDiscoRule, MetaModels, Trainable, chunk_rollout, learning_rollout, zero_memory,
)
from disco_experiments.intrinsic_experiment import (
    distance, dummy_rollout, finite_metrics, make_lifetime, make_model, read_checkpoint,
)
from disco_experiments.release_train import atomic_pickle, collect_fn


class Catch(CatchJittableEnvironment):
    """Give the shared intrinsic learner an explicit LAST-to-FIRST reset slot."""
    def _single_env_step(self, env_state, action):
        next_rng, key = jax.random.split(env_state.rng)
        resetting = self._env.is_terminal(env_state.state)
        state = jax.lax.cond(
            resetting, lambda: self._env.episode_reset(key, env_state.state),
            lambda: self._env.step(key, env_state.state, action))
        kind = jnp.where(resetting, dm_env.StepType.FIRST,
                         jnp.where(self._env.is_terminal(state), dm_env.StepType.LAST, dm_env.StepType.MID))
        return EnvState(state=state, rng=next_rng), types.EnvironmentTimestep(
            step_type=kind, observation=self._env.render(state), reward=self._env.reward(state))


def build(c, batch, context=True):
    shape = get_config_catch()
    shape.rows, shape.columns = c["rows"], c["columns"]
    env = Catch(batch, shape)
    settings = official.get_settings_disco()
    settings.learning_rate = c["agent_learning_rate"]
    agent = official.Agent(single_observation_spec=env.single_observation_spec(),
                           single_action_spec=env.single_action_spec(), agent_settings=settings,
                           batch_axis_name=None)
    if context:
        agent.update_rule = ContextDiscoRule(settings.update_rule, env.single_observation_spec()["observation"],
                                             int(env.single_action_spec().maximum) + 1)
    return env, agent


def random_models(model, env, seed):
    r, g, v, c = jax.random.split(jax.random.PRNGKey(seed), 4)
    rollout = dummy_rollout(env)
    memory = zero_memory(env.batch_size, model.width)
    def trainable(parameters, optimizer):
        return Trainable(parameters, optimizer.init(parameters))
    return MetaModels(trainable(model.agent.update_rule.init_params(r)[0], model.rule_opt),
                      trainable(model.reward.init(g, rollout, memory), model.reward_opt),
                      trainable(model.lifetime.init(v, rollout, memory), model.value_opt),
                      trainable(model.critic.init(c, rollout.observations), model.value_opt))


def discovery(c, folder, arm, model, env, initial, reset, support, query):
    update = model.meta_step(support, query, c["inner_length"])
    checkpoint = folder / "discovery.pkl"
    models, done, physical = initial, 0, 0
    if checkpoint.exists():
        previous = read_checkpoint(checkpoint)
        assert previous["config"] == c and previous["arm"] == arm
        models, done, physical = jax.device_put(previous["models"]), previous["lifetimes"], previous["moves"]
    for life in range(done, c["lifetimes"]):
        key, state = reset(jax.random.fold_in(jax.random.PRNGKey(c["meta_seed"]), life + 1))
        for window in range(c["windows_per_lifetime"]):
            key, sample = jax.random.split(key)
            new, state, metrics = update(models, state, sample, window + 1 == c["windows_per_lifetime"])
            if arm == "reward_only":
                new = new._replace(rule=initial.rule, critic=initial.critic)
            models = new
            physical += int(finite_metrics(metrics)["steps"])
        if (life + 1) % 4 == 0:
            atomic_pickle(checkpoint, dict(models=jax.device_get(models), config=c, arm=arm,
                                           lifetimes=life+1, moves=physical))
            print(f"{arm} discovery {life+1}/{c['lifetimes']} lifetimes, {physical} moves", flush=True)
    changes = {name: float(distance(a.params, b.params)) for name, a, b in zip(models._fields, models, initial)}
    assert all(np.isfinite(list(changes.values()))) and changes["reward"] > 0 and changes["lifetime"] > 0
    assert (changes["rule"] > 0) == (arm == "full")
    assert (changes["critic"] > 0) == (arm == "full")
    rounds = c["lifetimes"] * c["windows_per_lifetime"]
    save(folder / "discovery.json", dict(moves=physical, meta_updates=rounds,
                                         agent_updates=rounds*c["inner_steps"], changes=changes))
    return models


def evaluation(c, agent):
    # 100 parallel boards, 10 independent games per board.
    env, _ = build(c, 100)
    assert c["evaluation_episodes"] % env.batch_size == 0
    slots = c["rows"] * (c["evaluation_episodes"] // env.batch_size)
    @jax.jit
    def score(params, key):
        key, akey, ekey = jax.random.split(key, 3)
        def step(carry, rng):
            es, ts, actor = carry
            ats, actor = agent.actor_step(params, rng, ts, actor)
            es, ts = env.step(es, ats.actions)
            return (es, ts, actor), jnp.array([(ts.reward > 0).sum(), (ts.step_type == dm_env.StepType.LAST).sum()])
        _, counts = jax.lax.scan(step, (*env.reset(ekey), agent.initial_actor_state(akey)),
                                 jax.random.split(key, slots))
        return counts.sum(axis=0)
    return score


def fresh_agents(c, folder, arm, model, agent, models, reset, support, query):
    reference = arm == "published"
    rule = load_disco103() if reference else models.rule.params
    @jax.jit
    def round_step(state, rng):
        skey, lkey, qkey = jax.random.split(rng, 3)
        actor, es, ts, batch, _, _ = support(state.learner.params, state.actor, state.env_state, state.timestep, skey)
        memory = state.reward_memory
        if not reference:
            rewards, memory = model.reward.apply(models.reward.params, batch, memory)
            batch = learning_rollout(batch, rewards)
        def learn(learner, item):
            data, key = item
            learner, _, _ = agent.learner_step(key, data, learner, data.first_state(time_axis=0), rule,
                                               is_meta_training=False)
            return learner, None
        learner, _ = jax.lax.scan(learn, state.learner, (chunk_rollout(batch, c["inner_length"]),
                                                        jax.random.split(lkey, c["inner_steps"])))
        actor, es, ts, batch, _, _ = query(learner.params, actor, es, ts, qkey)
        if not reference:
            _, memory = model.reward.apply(models.reward.params, batch, memory)
        return state._replace(learner=learner, actor=actor, env_state=es, timestep=ts, reward_memory=memory)
    score = evaluation(c, agent)
    rows = []
    for seed in c["fresh_agent_seeds"]:
        key, state = reset(jax.random.PRNGKey(seed))
        score_key = jax.random.PRNGKey(99700 + seed)
        results = {}
        for i in range(c["windows_per_lifetime"] + 1):
            if i in c["evaluation_rounds"]:
                caught, episodes = map(int, score(state.learner.params, score_key))
                assert episodes == c["evaluation_episodes"]
                results[i*c["inner_steps"]] = caught
            if i < c["windows_per_lifetime"]:
                key, sample = jax.random.split(key)
                state = round_step(state, sample)
        params = jax.device_get(state.learner.params)
        assert all(np.isfinite(p).all() for p in jax.tree.leaves(params))
        path = folder / f"policy_{seed}.pkl"
        atomic_pickle(path, params)
        assert tuple(map(int, score(jax.device_put(read_checkpoint(path)), score_key))) == (caught, episodes)
        rows.append(dict(seed=seed, catches=results, episodes=episodes))
        print(arm, seed, results, flush=True)
    save(folder / "evaluation.json", dict(config=c, arm=arm, gpu=jax.devices()[0].device_kind, rows=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["full", "reward_only", "frozen", "published"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if jax.devices()[0].platform != "gpu":
        raise RuntimeError("Run this experiment on the Runpod GPU")
    c = json.loads((ROOT / "configs/catch64_seed8501.json").read_text())
    folder = args.output / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    env, agent = build(c, c["meta_streams"], args.arm != "published")
    reset = make_lifetime(env, agent, c["hidden_size"])
    support = collect_fn(env, agent, c["inner_length"] * c["inner_steps"])
    query = collect_fn(env, agent, c["query_length"])
    model = make_model(agent, c)
    models = None
    if args.arm != "published":
        models = random_models(model, env, c["meta_seed"])
    if args.arm in ("full", "reward_only"):
        models = discovery(c, folder, args.arm, model, env, models, reset, support, query)
    fresh_agents(c, folder, args.arm, model, agent, models, reset, support, query)


if __name__ == "__main__":
    main()
