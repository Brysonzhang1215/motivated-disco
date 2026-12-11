"""Fresh seed-0 Asterix training with the final discovered reward held frozen."""
import argparse
import faulthandler
import fcntl
import json
import pickle
import signal
import time
from pathlib import Path

import jax
import numpy as np

from disco_experiments.asterix_env import AsterixBatch, collector
from disco_experiments.asterix_train import actor_fn, build, compact_score, evaluate
from disco_experiments.asterix_intrinsic import IntrinsicEngine, LifetimeRunner, State, manifest, tree_digest
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.doorkey_train import digest, mirror_checkpoint, save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.intrinsic import zero_memory
from disco_experiments.release_train import atomic_pickle


def train(config, output, durable, discovery, baseline):
    output.mkdir(parents=True, exist_ok=True)
    discovered = json.loads((discovery / 'result.json').read_text())
    assert discovered['completed'] and discovered['physical_steps'] == config['discovery_steps']
    assert digest(discovery / 'discovery.pkl') == discovered['discovery_sha256']
    with (discovery / 'discovery.pkl').open('rb') as f: saved_reward = pickle.load(f)
    assert saved_reward['manifest']['config'] == config and saved_reward['selection'] == config['checkpoint_selection']
    models = jax.device_put(saved_reward['models'])
    reward_digest, value_digest = tree_digest(models.reward.params), tree_digest(models.lifetime.params)
    assert reward_digest == discovered['reward_digest'] and value_digest == discovered['lifetime_digest']
    env = AsterixBatch(range(config['training_seed_start'], config['training_seed_start'] + config['actor_streams']))
    agent = build(env, config)
    engine = IntrinsicEngine(agent, config)
    verify_frozen_rule(models, engine.eta)
    meta = manifest(config, 'frozen_reward_training')
    meta.update(discovery_sha256=discovered['discovery_sha256'], reward_digest=reward_digest,
                lifetime_digest=value_digest, outer_updates=0,
                baseline_result_sha256=digest(baseline / 'result.json'))
    key, lkey, akey = jax.random.split(jax.random.PRNGKey(config['seed']), 3)
    learner = jax.jit(agent.initial_learner_state)(lkey)
    initial = jax.device_get(learner.params)
    with (baseline / 'checkpoint.pkl').open('rb') as f: original = pickle.load(f)
    assert tree_digest(initial) == tree_digest(original['initial']), 'Final agent must use the original fresh seed-0 initialization'
    meta['initial_agent_digest'] = tree_digest(initial)
    assert meta['initial_agent_digest'] not in [x['final_agent_digest'] for x in discovered['completed_lifetimes']]
    del original
    actor = agent.initial_actor_state(akey)
    memory = zero_memory(config['actor_streams'], config['hidden_size'])
    replay = CompactReplay(config['replay_capacity'], 17000 + config['seed'])
    history, controls, prior, evaluation_actions = [], None, 0., 0
    updates = collections = tail_moves = 0
    path = output / 'checkpoint.pkl'
    if path.exists():
        with path.open('rb') as f: saved = pickle.load(f)
        assert saved['manifest'] == meta
        learner, actor, key, memory = jax.device_put(saved['state'])
        env, replay, initial, history, controls = (saved[k] for k in ('env', 'replay', 'initial', 'history', 'controls'))
        updates, collections, tail_moves, prior, evaluation_actions = (saved[k] for k in
            ('updates', 'collections', 'tail_moves', 'seconds', 'evaluation_actions'))
    for name, value in [('manifest', meta), ('config', config), ('agent_settings', agent.settings.to_dict())]:
        save_json(output / (name + '.json'), value)
    collect, act = collector(env, agent, config['rollout_length']), actor_fn(agent)
    ts = jax.device_put(env.ts)
    eta = engine.eta

    @jax.jit
    def learn(learner, batch, rng):
        new, _, logs = agent.learner_step(rng, batch, learner, batch.first_state(time_axis=0), eta, is_meta_training=False)
        return new, {k: logs[k] for k in ('global_update_norm', 'global_gradient_norm', 'total_loss', 'entropy')}

    started = time.monotonic()
    elapsed = lambda: prior + time.monotonic() - started

    def score(params, start, episodes, mode='sampled'):
        nonlocal evaluation_actions
        value = evaluate(params, agent, act, config, start, episodes, mode)
        evaluation_actions += sum(value['lengths'])
        return value

    def save():
        jax.effects_barrier()
        atomic_pickle(path, dict(manifest=meta, state=jax.device_get((learner, actor, key, memory)),
            env=env, replay=replay, initial=initial, history=history, controls=controls,
            updates=updates, collections=collections, tail_moves=tail_moves, seconds=elapsed(),
            evaluation_actions=evaluation_actions))
        save_json(output / 'progress.json', history)

    if controls is None:
        controls = {mode: score(initial, config['development_seed_start'], config['development_episodes'], mode)
                    for mode in ('sampled', 'random')}
        controls['untrained'] = controls.pop('sampled')
    save_json(output / 'controls_development.json', controls)
    target = config['training_steps']
    thresholds = sorted({0, 25000, 100000, 250000, 500000, target} |
                        set(range(config['evaluation_every'], target, config['evaluation_every'])))
    assert [r['threshold'] for r in history] == thresholds[:len(history)]
    next_save = (env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
    next_log = (env.steps // 50000 + 1) * 50000
    logs = {}
    while True:
        if len(history) < len(thresholds) and env.steps >= thresholds[len(history)]:
            value = score(learner.params, config['development_seed_start'], config['development_episodes'])
            row = dict(threshold=thresholds[len(history)], physical_steps=env.steps, updates=updates,
                       seconds=elapsed(), evaluation=value, metrics=logs)
            history.append(row); save()
            print('EVALUATION', json.dumps({**row, 'evaluation': compact_score(value)}), flush=True)
        if env.steps >= next_save or env.steps == target:
            save(); mirror_checkpoint(output, durable, env.steps)
            next_save = (env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
        if env.steps == target: break
        before = env.steps
        if target - before >= config['actor_streams'] * config['rollout_length']:
            key, ckey, lkey = jax.random.split(key, 3)
            actor, ts, raw = collect(learner.params, actor, ts, ckey)
            labelled, memory = engine.label(models.reward.params, raw, memory, raw.discounts[:-1] > 0)
            replay.add(labelled)
            if replay.size >= config['replay_batch']:
                learner, metrics = learn(learner, replay.sample(config['replay_batch']), lkey)
                logs = {k: float(v) for k, v in jax.device_get(metrics).items()}
                assert all(np.isfinite(v) for v in logs.values()), logs
                updates += 1
            collections += 1
        else:
            tail_moves = target - before
            state = State(learner, actor, key, memory, zero_memory(config['actor_streams'], config['hidden_size']))
            runner = LifetimeRunner(engine, models, dict(env=env, state=state))
            runner.finish_tail(target)
            learner, actor, key, memory, _ = runner.state
            ts = runner.ts
        assert before < env.steps <= target
        if env.steps >= next_log:
            status = dict(phase='frozen_reward_training', physical_steps=env.steps, target=target,
                updates=updates, seconds=elapsed(), recent_score=float(np.mean(env.recent_scores)) if env.recent_scores else None)
            save_json(output / 'status.json', status); print(json.dumps(status), flush=True)
            next_log = (env.steps // 50000 + 1) * 50000
    host = jax.device_get(learner)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(host))
    assert updates == collections - ((config['replay_batch'] + config['actor_streams'] - 1) // config['actor_streams'] - 1)
    verify_frozen_rule(models, engine.eta)
    assert tree_digest(models.reward.params) == reward_digest and tree_digest(models.lifetime.params) == value_digest
    assert tree_digest(host.params) != meta['initial_agent_digest']
    atomic_pickle(output / 'policy.pkl', host.params)
    final = {mode: score(host.params, config['final_seed_start'], config['final_episodes'], mode)
             for mode in ('sampled', 'greedy')}
    final['untrained'] = score(initial, config['final_seed_start'], config['final_episodes'])
    final['random'] = score(initial, config['final_seed_start'], config['final_episodes'], 'random')
    result = dict(completed=True, physical_steps=env.steps, updates=updates, collections=collections,
        tail_moves=tail_moves, seconds=elapsed(), seed=config['seed'], outer_updates=0,
        training_episodes=int(env.episodes.sum()), training_external_reward=env.total_reward,
        learner_finite=True, rule_sha256=meta['rule_sha256'], reward_digest=reward_digest,
        lifetime_digest=value_digest, discovery_steps=discovered['physical_steps'],
        discovery_sha256=discovered['discovery_sha256'], fresh_initial_agent_digest=meta['initial_agent_digest'],
        policy_sha256=digest(output / 'policy.pkl'), checkpoint_sha256=digest(path),
        evaluation=final, evaluation_actions=evaluation_actions)
    save_json(output / 'result.json', result)
    print('TRAINING_COMPLETE', json.dumps({k: compact_score(v) for k, v in final.items()}), flush=True)


def main():
    faulthandler.enable(); faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'output', 'discovery', 'baseline'): parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--durable', type=Path)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(json.loads(args.config.read_text()), args.output, args.durable, args.discovery, args.baseline)


if __name__ == '__main__': main()
