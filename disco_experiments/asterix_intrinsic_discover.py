"""Four sequential 100M-action intrinsic-only discovery lifetimes on Runpod."""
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

from disco_experiments.asterix_env import AsterixBatch
from disco_experiments.asterix_train import actor_fn, build, compact_score, evaluate
from disco_experiments.asterix_intrinsic import (
    IntrinsicEngine, LifetimeRunner, dummy_rollout, manifest, start_lifetime, tree_digest,
)
from disco_experiments.doorkey_train import digest, mirror_checkpoint, save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.release_train import atomic_pickle


def discover(config, output, durable):
    output.mkdir(parents=True, exist_ok=True)
    meta = manifest(config, 'discovery')
    agent = build(AsterixBatch([config['discovery_seed_start']] * config['actor_streams']), config)
    engine = IntrinsicEngine(agent, config)
    act = actor_fn(agent)
    models = engine.initialize(jax.random.PRNGKey(config['meta_seed']), dummy_rollout(config))
    initial_models = jax.device_get(models)
    life, completed, history = None, [], []
    prior = 0.
    evaluation_actions = 0
    path = output / 'checkpoint.pkl'
    if path.exists():
        with path.open('rb') as f: previous = pickle.load(f)
        assert previous['manifest'] == meta
        models = jax.device_put(previous['models'])
        initial_models = previous['initial_models']
        life, completed, history, prior = (previous[k] for k in ('life', 'completed_lifetimes', 'history', 'seconds'))
        evaluation_actions = previous['evaluation_actions']
        verify_frozen_rule(models, engine.eta)
    for name, value in [('manifest', meta), ('config', config), ('agent_settings', agent.settings.to_dict())]:
        save_json(output / (name + '.json'), value)
    started = time.monotonic()
    elapsed = lambda: prior + time.monotonic() - started
    runner = None

    def total_steps():
        return sum(r['physical_steps'] for r in completed) + (runner.env.steps if runner else 0)

    def save():
        current = runner.snapshot() if runner else None
        verify_frozen_rule(models, engine.eta)
        atomic_pickle(path, dict(manifest=meta, models=jax.device_get(models), initial_models=initial_models,
            life=current, completed_lifetimes=completed, history=history, seconds=elapsed(),
            evaluation_actions=evaluation_actions))
        save_json(output / 'progress.json', history)
        status = dict(phase='discovery', physical_steps=total_steps(), target=config['discovery_steps'],
                      completed_lifetimes=len(completed), lifetime_steps=runner.env.steps if runner else 0,
                      meta_updates=sum(x['meta_updates'] for x in completed) + (runner.saved['windows'] if runner else 0),
                      seconds=elapsed(), evaluation_actions=evaluation_actions,
                      last_event=history[-1] if history else None)
        save_json(output / 'status.json', status)
        mirror_checkpoint(output, durable, total_steps())

    while len(completed) < config['lifetimes']:
        index = len(completed)
        life = life or start_lifetime(config, index, engine)
        runner = LifetimeRunner(engine, models, life)
        runner.warmup()
        save()
        print('LIFETIME', json.dumps(dict(index=index, steps=runner.env.steps,
            initial_agent_digest=life['initial_agent_digest'], reward_digest=tree_digest(models.reward.params))), flush=True)
        next_save = (runner.env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
        next_eval = (runner.env.steps // config['discovery_evaluation_every'] + 1) * config['discovery_evaluation_every']
        last_logged = runner.env.steps
        while runner.env.steps < config['lifetime_steps']:
            logs = runner.window(config['lifetime_steps'])
            models = runner.models
            if runner.env.steps >= next_eval:
                score = evaluate(runner.state.learner.params, agent, act, config,
                    config['discovery_evaluation_seed_start'] + 1000 * index, config['development_episodes'])
                evaluation_actions += sum(score['lengths'])
                row = dict(lifetime=index, lifetime_steps=runner.env.steps, physical_steps=total_steps(),
                           seconds=elapsed(), evaluation=score, metrics=logs)
                history.append(row)
                print('DEVELOPMENT', json.dumps({**row, 'evaluation': compact_score(score)}), flush=True)
                next_eval = (runner.env.steps // config['discovery_evaluation_every'] + 1) * config['discovery_evaluation_every']
            if runner.env.steps >= next_save or runner.env.steps == config['lifetime_steps']:
                save()
                next_save = (runner.env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
            if runner.env.steps - last_logged >= 50000:
                status = dict(phase='discovery', physical_steps=total_steps(), target=config['discovery_steps'],
                    lifetime=index, lifetime_steps=runner.env.steps, updates=runner.saved['updates'],
                    meta_updates=runner.saved['windows'], seconds=elapsed(), metrics=logs,
                    recent_score=float(np.mean(runner.env.recent_scores)) if runner.env.recent_scores else None)
                save_json(output / 'status.json', status)
                print(json.dumps(status), flush=True)
                last_logged = runner.env.steps
        current = runner.snapshot()
        assert runner.env.steps == config['lifetime_steps']
        assert current['updates'] == current['windows'] * config['inner_steps']
        assert current['collections'] == current['warmup_collections'] + current['updates'] + current['query_backlog']
        assert current['warmup_steps'] + current['support_steps'] + current['query_steps'] == runner.env.steps
        assert current['initial_agent_digest'] != tree_digest(runner.state.learner.params)
        final = dict(index=index, physical_steps=runner.env.steps, agent_updates=current['updates'],
            meta_updates=current['windows'], warmup_steps=current['warmup_steps'],
            collections=current['collections'], warmup_collections=current['warmup_collections'],
            deferred_query_updates=current['query_backlog'],
            support_steps=current['support_steps'], query_steps=current['query_steps'],
            initial_agent_digest=current['initial_agent_digest'], final_agent_digest=tree_digest(runner.state.learner.params),
            reward_digest=tree_digest(models.reward.params), external_reward=runner.env.total_reward,
            episodes=int(runner.env.episodes.sum()))
        atomic_pickle(output / f'lifetime_{index}.pkl', dict(life=current, models=jax.device_get(models), summary=final))
        if durable is not None:
            import shutil
            shutil.copyfile(output / f'lifetime_{index}.pkl', durable / f'lifetime_{index}.pkl')
            assert digest(output / f'lifetime_{index}.pkl') == digest(durable / f'lifetime_{index}.pkl')
        completed.append(final)
        life = runner = None
        save()
        print('LIFETIME_COMPLETE', json.dumps(final), flush=True)
    assert total_steps() == config['discovery_steps']
    changes = {}
    for name in ('reward', 'lifetime'):
        new = jax.tree.leaves(jax.device_get(getattr(models, name).params))
        old = jax.tree.leaves(getattr(initial_models, name).params)
        changes[name] = float(np.sqrt(sum(np.square(a-b).sum() for a, b in zip(new, old, strict=True))))
        assert np.isfinite(changes[name]) and changes[name] > 0
    verify_frozen_rule(models, engine.eta)
    atomic_pickle(output / 'discovery.pkl', dict(manifest=meta, models=jax.device_get(models),
        physical_steps=total_steps(), completed_lifetimes=completed, selection=config['checkpoint_selection']))
    result = dict(completed=True, physical_steps=total_steps(), lifetime_steps=config['lifetime_steps'],
        lifetimes=len(completed), completed_lifetimes=completed, seconds=elapsed(),
        meta_updates=sum(x['meta_updates'] for x in completed),
        agent_updates=sum(x['agent_updates'] for x in completed), rule_outer_updates=0,
        trainable_outer_networks=['intrinsic_reward', 'lifetime_value'], parameter_change_l2=changes,
        rule_sha256=meta['rule_sha256'], reward_digest=tree_digest(models.reward.params),
        lifetime_digest=tree_digest(models.lifetime.params), discovery_sha256=digest(output / 'discovery.pkl'),
        checkpoint_sha256=digest(path), evaluation_actions=evaluation_actions)
    save_json(output / 'result.json', result)
    print('DISCOVERY_COMPLETE', json.dumps(result), flush=True)


def main():
    faulthandler.enable(); faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--durable', type=Path)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        discover(json.loads(args.config.read_text()), args.output, args.durable)


if __name__ == '__main__': main()
