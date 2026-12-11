"""CPU benchmark using the unmodified released Disco103 learner and MinAtar."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import jax
import numpy as np
import psutil
from disco_rl import agent as official, types
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.minatar_env import MinAtarBatch
from disco_experiments.release_train import atomic_pickle, json_value
from disco_experiments.runner import metadata, save_json


def build(env, learning_rate):
    settings = official.get_settings_disco()
    settings.learning_rate = learning_rate
    return official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=settings,
        batch_axis_name=None)


def compact_actor(agent):
    def act(params, key, timestep, state):
        ats, state = agent.actor_step(params, key, timestep, state)
        return ats.replace(agent_outs={'logits': ats.logits}), state
    return jax.jit(act)


def collect(env, act, params, actor, key, length):
    keys = jax.random.split(key, length + 1)
    records = []
    for action_key in keys[:-1]:
        ats, actor = act(params, action_key, env.ts, actor)
        records.append(jax.device_get(ats))
        env.step(np.asarray(ats.actions))
    bootstrap, _ = act(params, keys[-1], env.ts, actor)
    records.append(jax.device_get(bootstrap))
    stacked = jax.tree.map(lambda *xs: np.stack(xs), *records)
    return actor, types.ActorRollout.from_timestep(stacked)


def evaluate(params, agent, act, config, mode='sampled', seeds=None):
    seeds = list(seeds) if seeds is not None else list(range(
        config['development_seed_start'], config['development_seed_start'] + config['evaluation_episodes']))
    returns, lengths, truncated = [], [], []
    for offset in range(0, len(seeds), config['evaluation_batch']):
        selected = seeds[offset:offset + config['evaluation_batch']]
        env = MinAtarBatch(config['game'], len(selected), seeds=selected, eval_mode=True,
            sticky=config['sticky_action_probability'], ramping=config['difficulty_ramping'])
        actor = agent.initial_actor_state(jax.random.PRNGKey(13))
        rng = np.random.default_rng(83000 + selected[0])
        key = jax.random.PRNGKey(73000 + selected[0])
        for _ in range(config['evaluation_episode_cap']):
            if mode == 'random':
                actions = rng.integers(0, 6, len(selected), dtype=np.int32)
            elif mode == 'always_fire':
                actions = np.full(len(selected), 5, np.int32)
            else:
                key, action_key = jax.random.split(key)
                ats, actor = act(params, action_key, env.ts, actor)
                actions = np.asarray(ats.actions if mode == 'sampled' else np.argmax(ats.logits, axis=-1))
            env.step(actions)
            if env.last.all():
                break
        returns.extend(env.scores().tolist())
        lengths.extend(env.lengths().tolist())
        truncated.extend((~env.last).tolist())
    return dict(mean_return=float(np.mean(returns)), median_return=float(np.median(returns)),
        std_return=float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.,
        returns=returns, lengths=lengths, seeds=seeds, truncated=truncated,
        truncated_episodes=sum(truncated))


def comparison(evaluation, controls):
    best = max(controls, key=lambda label: controls[label]['mean_return'])
    differences = np.asarray(evaluation['returns']) - np.asarray(controls[best]['returns'])
    rng = np.random.default_rng(7621)
    samples = differences[rng.integers(len(differences), size=(10000, len(differences)))].mean(1)
    ci = np.quantile(samples, [.025, .975]).tolist()
    relative_gate = evaluation['mean_return'] >= 1.2 * controls[best]['mean_return']
    return dict(strongest_control=best, mean_improvement=float(differences.mean()),
        paired_bootstrap_95_ci=ci, passes_development_gate=bool(relative_gate and ci[0] > 0),
        gate='At least 20% higher mean than strongest control and positive paired 95% bootstrap lower bound; development evidence only')


def run(config, output, continue_from=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())['config'] == config
    else:
        save_json(manifest_path, dict(config=config, hardware=metadata(),
            scope='Development pilot; final test episode seeds reserved and unscored',
            minatar_commit='4241f24685622cfb52f843cab9bbcf385a53484a',
            disco_commit='9059a29f7121d60948f25ef165e08e050e9399c8',
            rule_sha256=weight_sha256(),
            architecture='Released MLP512x512, action-model LSTM128, full logits/y/z/q/aux_pi heads; frozen Disco103 and lifetime meta-memory',
            environment='Official Space Invaders; all 6 actions; sticky 0.1; difficulty ramping; raw 10x10x6 binary observation',
            collector='28 actions plus bootstrap; reset observation at LAST; nonphysical LAST-to-FIRST reset; uniform FIFO insert before sample',
            changes='CPU JIT, lossless packed replay, unused historical outputs omitted; learning-rate and compute budget explicitly configured',
            final_test_seed_start=3000000, final_test_episodes=128,
            continuation=str(continue_from) if continue_from else None))
        snapshot = output/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        for name in ['minatar_train.py','minatar_env.py','compact_replay.py']:
            (snapshot/name).write_bytes((Path(__file__).parent/name).read_bytes())
    if (output/'result.json').exists() and json.loads((output/'result.json').read_text()).get('completed'):
        print('Already completed', output, flush=True)
        return
    env = MinAtarBatch(config['game'], config['actor_streams'], seed=config['seed']+100,
        sticky=config['sticky_action_probability'], ramping=config['difficulty_ramping'])
    agent = build(env, config['learning_rate'])
    eta = load_disco103()
    expected, _ = jax.eval_shape(agent.update_rule.init_params, jax.random.PRNGKey(0))
    assert jax.tree.structure(expected) == jax.tree.structure(eta)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(eta)):
        assert a.shape == b.shape and a.dtype == b.dtype
    save_json(output/'agent_settings.json', json.loads(json.dumps(agent.settings.to_dict(), default=json_value)))
    act = compact_actor(agent)
    metrics_keys = ['total_loss','global_gradient_norm','global_update_norm','entropy','q_loss','pi_loss','agent_q_mean','pi_hat_entropy']
    @jax.jit
    def learn(learner, batch, key):
        learner, _, logs = agent.learner_step(rng=key, rollout=batch,
            learner_state=learner, agent_net_state={}, update_rule_params=eta, is_meta_training=False)
        return learner, {k: logs[k] for k in metrics_keys}
    key, lkey, akey = jax.random.split(jax.random.PRNGKey(config['seed']), 3)
    learner = jax.jit(agent.initial_learner_state)(lkey)
    actor = agent.initial_actor_state(akey)
    assert not jax.tree.leaves(actor)
    initial = jax.device_get(learner.params)
    replay = CompactReplay(config['replay_capacity'], 17000+config['seed'])
    updates = processed = 0
    history = []
    controls = None
    prior_seconds = 0.
    checkpoint = output/'checkpoint.pkl'
    restore = checkpoint if checkpoint.exists() else Path(continue_from)/'checkpoint.pkl' if continue_from else None
    if restore:
        with restore.open('rb') as f:
            p = pickle.load(f)
        if restore == checkpoint:
            assert p['config'] == config
        else:
            mutable = {'physical_steps','wall_limit_seconds'}
            assert {k:v for k,v in p['config'].items() if k not in mutable} == {k:v for k,v in config.items() if k not in mutable}
            assert config['physical_steps'] >= p['config']['physical_steps']
        learner = jax.device_put(p['learner'])
        actor, key = jax.device_put(p['actor']), jax.device_put(p['key'])
        env, replay = p['env'], p['replay']
        updates, processed, history = p['updates'], p['processed'], p['history']
        controls, prior_seconds = p['controls'], p['elapsed_seconds']
        initial = p['initial']
        print('Exact continuation at', env.steps, 'physical steps', flush=True)
    if controls is None:
        controls = {mode:evaluate(learner.params, agent, act, config, mode)
                    for mode in ['random','always_fire','sampled']}
        controls['untrained'] = controls.pop('sampled')
    save_json(output/'controls.json', controls)
    print('Controls', json.dumps({k:round(v['mean_return'],3) for k,v in controls.items()}), flush=True)
    params_count = sum(x.size for x in jax.tree.leaves(learner.params))
    def save_checkpoint():
        atomic_pickle(checkpoint, dict(config=config, learner=jax.device_get(learner),
            actor=jax.device_get(actor), key=jax.device_get(key), env=env, replay=replay,
            updates=updates, processed=processed, history=history, controls=controls,
            elapsed_seconds=prior_seconds+time.perf_counter()-start, initial=initial))
    metrics = {}
    def record():
        evaluation = evaluate(learner.params, agent, act, config)
        row = dict(physical_steps=env.steps, updates=updates,
            processed_transitions=processed,
            cumulative_training_extrinsic_reward=float(np.sum(env.finished_scores)+env.running_return.sum()),
            elapsed_seconds=prior_seconds+time.perf_counter()-start,
            online_recent_mean_return=float(np.mean(env.finished_scores[-100:])) if env.finished_scores else None,
            episodes=int(env.episodes.sum()), evaluation=evaluation,
            comparison=comparison(evaluation, controls), metrics=metrics,
            rss_mib=psutil.Process().memory_info().rss/2**20)
        history.append(row)
        save_json(output/'progress.json', dict(config=config, history=history))
        print(json.dumps({k:v for k,v in row.items() if k not in ['evaluation','comparison','metrics']} |
            dict(evaluation_mean=evaluation['mean_return'], gate=row['comparison']['passes_development_gate'], **metrics)), flush=True)
    next_eval = (env.steps//config['evaluate_every_steps']+1)*config['evaluate_every_steps']
    last_save = last_log = time.perf_counter()
    while env.steps < config['physical_steps'] and time.perf_counter()-start < config['wall_limit_seconds']:
        key, ckey, lkey = jax.random.split(key, 3)
        actor, rollout = collect(env, act, learner.params, actor, ckey, config['training_transitions'])
        replay.add(rollout)
        if replay.size < max(config['replay_batch'], config['replay_min_trajectories']):
            continue
        batch = replay.sample(config['replay_batch'])
        learner, logs = learn(learner, batch, lkey)
        metrics = {k:float(v) for k,v in jax.device_get(logs).items()}
        if not all(np.isfinite(v) for v in metrics.values()):
            save_checkpoint()
            raise FloatingPointError(metrics)
        updates += 1
        processed += int(batch.discounts[:-1].sum())
        if env.steps >= next_eval:
            record()
            save_checkpoint()
            last_save = time.perf_counter()
            next_eval += config['evaluate_every_steps']
        if time.perf_counter()-last_log >= 45:
            print(json.dumps(dict(physical_steps=env.steps, updates=updates,
                session_seconds=time.perf_counter()-start, recent_return=float(np.mean(env.finished_scores[-100:])) if env.finished_scores else None,
                entropy=metrics['entropy'])), flush=True)
            last_log = time.perf_counter()
        if time.perf_counter()-last_save >= 90:
            save_checkpoint()
            last_save = time.perf_counter()
    if not history or history[-1]['physical_steps'] != env.steps:
        record()
    save_checkpoint()
    moved = sum(float(np.sum((np.asarray(a)-np.asarray(b))**2)) for a,b in zip(
        jax.tree.leaves(initial),jax.tree.leaves(learner.params)))**.5
    result = dict(completed=env.steps >= config['physical_steps'], physical_steps=env.steps,
        updates=updates, processed_transitions=processed, parameters=params_count,
        parameter_l2_movement=moved, elapsed_seconds=prior_seconds+time.perf_counter()-start,
        controls={k:v['mean_return'] for k,v in controls.items()}, final=history[-1],
        scope='One-seed development result; no final test score or replicated claim',
        checkpoint_sha256=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest())
    save_json(output/'result.json', result)
    print('Finished', json.dumps({k:v for k,v in result.items() if k!='final'}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--continue-from')
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()), args.output, args.continue_from)


if __name__ == '__main__':
    main()
