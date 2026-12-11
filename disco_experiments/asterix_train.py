"""Original frozen Disco103, native MinAtar Asterix, one fresh training seed."""
import argparse
import faulthandler
import fcntl
import importlib.metadata
import inspect
import json
import os
import pickle
import signal
import time
from pathlib import Path

import jax
import numpy as np
import minatar.environment
import minatar.environments.asterix
from minatar import Environment
from disco_rl import agent as official
from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.asterix_env import AsterixBatch, collector
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.doorkey_train import digest, save_json, mirror_checkpoint
from disco_experiments.release_train import atomic_pickle, json_value


def source_hashes():
    files = ['disco_experiments/asterix_env.py', 'disco_experiments/asterix_train.py',
             'disco_experiments/asterix_verify.py', 'disco_experiments/compact_replay.py',
             'disco_experiments/doorkey_train.py', 'disco_experiments/doorkey_env.py',
             'disco_experiments/release_train.py', 'disco_experiments/agents.py',
             'disco_experiments/runner.py', 'vendor/disco_rl/disco_rl/agent.py',
             'vendor/disco_rl/disco_rl/networks/nets.py',
             'vendor/disco_rl/disco_rl/update_rules/disco.py']
    return {name: digest(ROOT / name) for name in files}


def native_metadata():
    dist = importlib.metadata.distribution('minatar')
    direct = json.loads(dist.read_text('direct_url.json'))
    return dict(version=dist.version, commit=direct['vcs_info']['commit_id'],
                sources={m.__name__: digest(inspect.getfile(m)) for m in
                         (minatar.environment, minatar.environments.asterix)})


def build(env, config):
    settings = official.get_settings_disco()
    assert settings.learning_rate == config['learning_rate']
    return official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=settings, batch_axis_name=None)


def actor_fn(agent):
    @jax.jit
    def act(params, key, ts, actor):
        ats, actor = agent.actor_step(params, key, ts, actor)
        return ats.actions, ats.logits, actor
    return act


def evaluate(params, agent, act, config, start, episodes, mode='sampled', verify_native=False):
    returns, lengths, capped = [], [], []
    for offset in range(0, episodes, config['evaluation_batch']):
        seeds = list(range(start + offset, min(start + offset + config['evaluation_batch'], start + episodes)))
        env = AsterixBatch(seeds, eval_mode=True)
        actor = agent.initial_actor_state(jax.random.PRNGKey(13))
        key = jax.random.PRNGKey(73000 + seeds[0])
        rng = np.random.default_rng(83000 + seeds[0])
        references = []
        if verify_native:
            for seed in seeds:
                game = Environment('asterix', sticky_action_prob=.1, difficulty_ramping=True)
                game.seed(seed); game.reset(); references.append(game)
        for _ in range(config['evaluation_episode_cap']):
            if mode == 'random':
                actions = rng.integers(0, 6, len(seeds), dtype=np.int32)
            else:
                key, akey = jax.random.split(key)
                actions, logits, actor = act(params, akey, env.ts, actor)
                actions = np.asarray(np.argmax(logits, axis=-1) if mode == 'greedy' else actions, np.int32)
            prior_last = env.last.copy()
            ts = env.step(actions)
            for i, game in enumerate(references):
                if not prior_last[i]:
                    reward, done = game.act(int(actions[i]))
                    assert reward == float(ts.reward[i]) and done == bool(env.last[i])
                    np.testing.assert_array_equal(game.state(), ts.observation['observation'][i])
            if env.last.all():
                break
        returns.extend(env.scores.tolist())
        lengths.extend(env.lengths.tolist())
        capped.extend((~env.last).tolist())
    return dict(episodes=episodes, mean_return=float(np.mean(returns)),
        median_return=float(np.median(returns)), std_return=float(np.std(returns, ddof=1)),
        mean_length=float(np.mean(lengths)), returns=returns, lengths=lengths,
        capped=capped, capped_episodes=sum(capped), episode_cap=config['evaluation_episode_cap'],
        seed_start=start, mode=mode)


def compact_score(value):
    return {k: v for k, v in value.items() if k not in ('returns', 'lengths', 'capped')}


def extension_checkpoint(directory, config):
    """Load a completed run, permitting only a larger total action budget."""
    original = json.loads((directory / 'manifest.json').read_text())
    result = json.loads((directory / 'result.json').read_text())
    previous = original['config']
    assert result['completed'] and result['outer_updates'] == 0
    assert previous == json.loads((directory / 'config.json').read_text())
    assert config == {**previous, 'training_steps': config['training_steps']}
    assert config['training_steps'] > previous['training_steps'] == result['physical_steps']
    assert original['native'] == native_metadata()
    assert original['rule_sha256'] == result['rule_sha256'] == weight_sha256()
    current_sources = source_hashes()
    assert current_sources.keys() == original['source_hashes'].keys()
    changed = [name for name, value in current_sources.items()
               if value != original['source_hashes'][name]]
    assert set(changed) <= {'disco_experiments/asterix_train.py',
                            'disco_experiments/asterix_verify.py'}, changed
    for name in ('checkpoint', 'policy'):
        assert digest(directory / (name + '.pkl')) == result[name + '_sha256']
    with (directory / 'checkpoint.pkl').open('rb') as f:
        saved = pickle.load(f)
    assert saved['manifest'] == original
    assert saved['env'].steps == result['physical_steps']
    assert saved['updates'] == result['updates'] and saved['collections'] == result['collections']
    settings = build(saved['env'], config).settings.to_dict()
    assert json.loads(json.dumps(settings, default=json_value)) == json.loads(
        (directory / 'agent_settings.json').read_text())
    provenance = dict(from_steps=result['physical_steps'], from_updates=result['updates'],
        target_steps=config['training_steps'], checkpoint_sha256=result['checkpoint_sha256'],
        policy_sha256=result['policy_sha256'], manifest_sha256=digest(directory / 'manifest.json'),
        prior_tail_moves=saved['tail_moves'], changed_source_files=changed,
        restored=['agent and target parameters', 'optimizer', 'learner recurrent state',
                  'actor state', 'JAX RNG', 'native environments and RNG',
                  'replay contents, cursor and RNG', 'training counters and evaluation history'],
        previous_evaluation={name: compact_score(score) for name, score in result['evaluation'].items()})
    return saved, provenance


def train(config, output, durable, resume_from=None):
    assert jax.devices()[0].platform == 'gpu', 'Run training and evaluation on Runpod GPU'
    assert config['game'] == 'asterix' and config['sticky_action_probability'] == .1 and config['difficulty_ramping']
    native = native_metadata()
    assert native['commit'] == config['minatar_commit']
    env = AsterixBatch(range(config['training_seed_start'], config['training_seed_start'] + config['actor_streams']))
    agent = build(env, config)
    eta = load_disco103()
    spec, _ = jax.eval_shape(agent.update_rule.init_params, jax.random.PRNGKey(0))
    assert jax.tree.structure(spec) == jax.tree.structure(eta)
    for expected, actual in zip(jax.tree.leaves(spec), jax.tree.leaves(eta), strict=True):
        assert expected.shape == actual.shape and expected.dtype == actual.dtype
    assert weight_sha256() == 'dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    manifest = dict(config=config, source_hashes=source_hashes(), native=native,
        rule_sha256=weight_sha256(), device=jax.devices()[0].device_kind, jax=jax.__version__,
        runtime={k: os.environ.get(k, '') for k in ('XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION')},
        algorithm='Unmodified released Disco103 settings, MLP512x512/action-model LSTM128, all heads and optimizer; frozen update rule',
        observation='Native 10x10x4 binary object and direction-trail channels; one frame',
        environment='Pinned upstream MinAtar Asterix; six actions; sticky 0.1; difficulty ramping; native rewards and termination',
        collector='Ordered native-environment callbacks; 28 transitions plus bootstrap; explicit nonphysical reset slot; terminal frame preserved',
        step_count='Exactly the requested physical training actions; reset slots, evaluation and preflight checks excluded', outer_updates=0)
    extension = None
    if resume_from is not None:
        assert output.resolve() != resume_from.resolve(), 'Keep the completed run unchanged'
        extension, provenance = extension_checkpoint(resume_from, config)
        manifest['resume'] = provenance
        save_json(output / 'resume.json', provenance)
    if (output / 'manifest.json').exists():
        assert json.loads((output / 'manifest.json').read_text()) == manifest
    save_json(output / 'manifest.json', manifest)
    save_json(output / 'config.json', config)
    save_json(output / 'agent_settings.json', agent.settings.to_dict())
    key, lkey, akey = jax.random.split(jax.random.PRNGKey(config['seed']), 3)
    learner = jax.jit(agent.initial_learner_state)(lkey)
    initial = jax.device_get(learner.params)
    actor = agent.initial_actor_state(akey)
    assert not jax.tree.leaves(actor)
    replay = CompactReplay(config['replay_capacity'], 17000 + config['seed'])
    updates = collections = tail_moves = 0
    history, prior, controls = [], 0., None
    checkpoint = output / 'checkpoint.pkl'
    saved = extension
    if checkpoint.exists():
        with checkpoint.open('rb') as f: saved = pickle.load(f)
        assert saved['manifest'] == manifest
    if saved is not None:
        learner, actor, key = jax.device_put(saved['state'])
        env, replay, initial = saved['env'], saved['replay'], saved['initial']
        history, prior, controls = saved['history'], saved['seconds'], saved['controls']
        updates, collections, tail_moves = saved['updates'], saved['collections'], saved['tail_moves']
        print('RESUMED', json.dumps(dict(physical_steps=env.steps, updates=updates,
            replay_size=replay.size, replay_cursor=replay.cursor, target=config['training_steps'])), flush=True)
    collect = collector(env, agent, config['rollout_length'])
    act = actor_fn(agent)
    ts = jax.device_put(env.ts)

    @jax.jit
    def learn(learner, batch, key):
        new, _, logs = agent.learner_step(key, batch, learner, batch.first_state(time_axis=0), eta, is_meta_training=False)
        return new, {name: logs[name] for name in ('global_update_norm', 'global_gradient_norm', 'total_loss', 'entropy')}

    started = time.monotonic()
    elapsed = lambda: prior + time.monotonic() - started

    def save():
        jax.effects_barrier()
        atomic_pickle(checkpoint, dict(manifest=manifest, state=jax.device_get((learner, actor, key)),
            env=env, replay=replay, initial=initial, history=history, updates=updates,
            collections=collections, tail_moves=tail_moves, seconds=elapsed(), controls=controls))

    if saved is not None:
        # Persist the entire restored state before collecting another action.
        save_json(output / 'controls_development.json', controls)
        save_json(output / 'progress.json', history)
        save()
    if controls is None:
        controls = {mode: evaluate(initial, agent, act, config, config['development_seed_start'],
                                    config['development_episodes'], mode)
                    for mode in ('random', 'sampled')}
        controls['untrained'] = controls.pop('sampled')
        save_json(output / 'controls_development.json', controls)
        print('CONTROLS', json.dumps({k: compact_score(v) for k, v in controls.items()}), flush=True)
        save()
    target = config['training_steps']
    thresholds = sorted({0, 25000, 100000, 250000, 500000, target} |
                        set(range(config['evaluation_every'], target, config['evaluation_every'])))
    assert [row['threshold'] for row in history] == thresholds[:len(history)]
    next_save = (env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
    next_log = (env.steps // 50000 + 1) * 50000
    metrics = {}
    while True:
        if len(history) < len(thresholds) and env.steps >= thresholds[len(history)]:
            score = evaluate(learner.params, agent, act, config, config['development_seed_start'], config['development_episodes'])
            row = dict(threshold=thresholds[len(history)], physical_steps=env.steps, updates=updates,
                       seconds=elapsed(), evaluation=score, metrics=metrics)
            history.append(row); save_json(output / 'progress.json', history); save()
            print('EVALUATION', json.dumps({**row, 'evaluation': compact_score(score)}), flush=True)
        if env.steps >= next_save or env.steps == target:
            save(); mirror_checkpoint(output, durable, env.steps)
            next_save = (env.steps // config['checkpoint_every'] + 1) * config['checkpoint_every']
        if env.steps == target:
            break
        before = env.steps
        if target - before >= config['actor_streams'] * config['rollout_length']:
            key, ckey, lkey = jax.random.split(key, 3)
            actor, ts, rollout = collect(learner.params, actor, ts, ckey)
            replay.add(rollout)  # device_get waits for every ordered callback.
            if replay.size >= config['replay_batch']:
                learner, logs = learn(learner, replay.sample(config['replay_batch']), lkey)
                metrics = {k: float(v) for k, v in jax.device_get(logs).items()}
                if not all(np.isfinite(v) for v in metrics.values()):
                    save(); raise FloatingPointError(metrics)
                updates += 1
            collections += 1
        else:
            tail_moves = target - before
            while env.steps < target:
                key, akey = jax.random.split(key)
                actions, _, actor = act(learner.params, akey, ts, actor)
                ts = jax.device_put(env.step(np.asarray(actions), target - env.steps))
        assert before < env.steps <= target
        if env.steps >= next_log:
            print(json.dumps(dict(physical_steps=env.steps, target=target, updates=updates,
                seconds=elapsed(), episodes=int(env.episodes.sum()), recent_score=float(np.mean(env.recent_scores)) if env.recent_scores else None)), flush=True)
            next_log = (env.steps // 50000 + 1) * 50000
    host = jax.device_get(learner)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(host))
    assert updates == collections - ((config['replay_batch'] + config['actor_streams'] - 1) // config['actor_streams'] - 1)
    assert weight_sha256() == manifest['rule_sha256']
    change = float(np.sqrt(sum(np.square(a - b).sum() for a, b in
                    zip(jax.tree.leaves(initial), jax.tree.leaves(host.params), strict=True))))
    assert change > 0
    atomic_pickle(output / 'policy.pkl', host.params)
    final = {mode: evaluate(host.params, agent, act, config, config['final_seed_start'], config['final_episodes'], mode)
             for mode in ('sampled', 'greedy')}
    final['untrained'] = evaluate(initial, agent, act, config, config['final_seed_start'], config['final_episodes'])
    final['random'] = evaluate(initial, agent, act, config, config['final_seed_start'], config['final_episodes'], 'random')
    result = dict(completed=True, physical_steps=env.steps, updates=updates, collections=collections,
        tail_moves=tail_moves, seconds=elapsed(), seed=config['seed'], outer_updates=0,
        training_episodes=int(env.episodes.sum()), training_reward=env.total_reward,
        learner_finite=True, parameter_change_l2=change, rule_sha256=weight_sha256(),
        policy_sha256=digest(output / 'policy.pkl'), checkpoint_sha256=digest(checkpoint), evaluation=final)
    if 'resume' in manifest:
        result.update(resumed_from_steps=manifest['resume']['from_steps'],
            additional_physical_steps=env.steps - manifest['resume']['from_steps'],
            continuation_seconds=time.monotonic() - started)
    save_json(output / 'result.json', result)
    print('TRAINING_COMPLETE', json.dumps({k: compact_score(v) for k, v in final.items()}), flush=True)


def main():
    faulthandler.enable(); faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--durable', type=Path)
    parser.add_argument('--resume-from', type=Path, help='Completed run directory to extend without resetting state')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(json.loads(args.config.read_text()), args.output, args.durable, args.resume_from)


if __name__ == '__main__':
    main()
