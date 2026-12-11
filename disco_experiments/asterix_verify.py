"""Runpod-only native adapter, collector and saved-checkpoint verification."""
import argparse
import faulthandler
import json
import pickle
import signal
import time
from pathlib import Path

import jax
import numpy as np
from minatar import Environment
from disco_experiments.asterix_env import AsterixBatch, collector
from disco_experiments.asterix_train import (actor_fn, build, compact_score, evaluate,
    extension_checkpoint, native_metadata, source_hashes)
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.doorkey_train import digest, save_json


def equal_trees(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(x, y)


def verify_resume(directory, config, output):
    saved, provenance = extension_checkpoint(directory, config)
    with (directory / 'policy.pkl').open('rb') as f:
        equal_trees(saved['state'][0].params, pickle.load(f))
    equal_trees(saved['state'], jax.device_get(jax.device_put(saved['state'])))
    agent = build(saved['env'], config)
    eta = load_disco103()

    @jax.jit
    def learn(learner, batch, key):
        return agent.learner_step(key, batch, learner, batch.first_state(time_axis=0),
                                  eta, is_meta_training=False)[0]

    # A full collect/replay/update cycle must survive a checkpoint round trip.
    restored = pickle.loads(pickle.dumps(saved))
    outcomes = []
    for state in (saved, restored):
        learner, actor, key = jax.device_put(state['state'])
        key, ckey, lkey = jax.random.split(key, 3)
        env, replay = state['env'], state['replay']
        actor, ts, rollout = collector(env, agent, config['rollout_length'])(
            learner.params, actor, jax.device_put(env.ts), ckey)
        replay.add(rollout)
        batch = replay.sample(config['replay_batch'])
        learner = learn(learner, batch, lkey)
        outcomes.append(jax.device_get((learner, actor, key, ts, rollout, batch)))
    equal_trees(*outcomes)
    assert pickle.dumps(saved['env']) == pickle.dumps(restored['env'])
    assert pickle.dumps(saved['replay']) == pickle.dumps(restored['replay'])
    proof = dict(passed=True, from_steps=provenance['from_steps'],
        checkpoint_sha256=provenance['checkpoint_sha256'],
        restored_state_exact=True, next_collection_and_update_exact=True,
        preflight_actions_excluded_from_training=True,
        checks=provenance['restored'])
    save_json(output / 'resume_verification.json', proof)
    print('RESUME_VERIFIED', json.dumps(proof), flush=True)


def preflight(config, output, resume_from=None):
    env = AsterixBatch(range(85010, 85018))
    direct = []
    for seed in env.seeds:
        game = Environment('asterix', sticky_action_prob=.1, difficulty_ramping=True)
        game.seed(seed); game.reset(); direct.append(game)
    rng = np.random.default_rng(85019)
    physical = resets = terminals = 0
    for _ in range(2048):
        actions = rng.integers(0, 6, env.batch_size, dtype=np.int32)
        was_last = env.last.copy()
        ts = env.step(actions)
        for i, game in enumerate(direct):
            if was_last[i]:
                game.reset(); reward, done, kind = 0., False, 0; resets += 1
            else:
                reward, done = game.act(int(actions[i])); kind = 2 if done else 1
                physical += 1; terminals += int(done)
            assert reward == float(ts.reward[i]) and done == bool(env.last[i]) and kind == int(ts.step_type[i])
            np.testing.assert_array_equal(game.state(), ts.observation['observation'][i])
            assert game.last_action == env.games[i].last_action
    assert env.steps == physical and int(env.episodes.sum()) == terminals and resets > 0
    ev = AsterixBatch([85020], eval_mode=True)
    for _ in range(10000):
        ev.step(np.array([0], np.int32))
        if ev.last.all(): break
    assert ev.last.all()
    stopped_steps, stopped_obs = ev.steps, ev.ts.observation['observation'].copy()
    ev.step(np.array([3], np.int32))
    assert ev.steps == stopped_steps and int(ev.ts.step_type[0]) == 2
    np.testing.assert_array_equal(ev.ts.observation['observation'], stopped_obs)

    env = AsterixBatch(range(85100, 85100 + config['actor_streams']))
    reference = pickle.loads(pickle.dumps(env))
    agent = build(env, config)
    learner = jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(85101))
    actor = agent.initial_actor_state(jax.random.PRNGKey(85102))
    collect = collector(env, agent, config['rollout_length'])
    ts = jax.device_put(env.ts)
    started = None
    for index in range(5):
        if index == 1: started = time.monotonic()
        actor, ts, rollout = collect(learner.params, actor, ts, jax.random.PRNGKey(85110 + index))
        host = jax.device_get(rollout)
        for step in range(config['rollout_length'] + 1):
            np.testing.assert_array_equal(host.observations['observation'][step], reference.ts.observation['observation'])
            np.testing.assert_array_equal(host.rewards[step], reference.ts.reward)
            np.testing.assert_array_equal(host.discounts[step], reference.ts.step_type != 2)
            if step < config['rollout_length']: reference.step(host.actions[step])
        assert env.steps == reference.steps
        equal_trees(env.ts, reference.ts)
    warm_seconds = time.monotonic() - started
    replay = CompactReplay(64, 85120); replay.add(rollout)
    restored = pickle.loads(pickle.dumps(replay))
    equal_trees(replay.sample(64), restored.sample(64))
    expected_bits = np.asarray(rollout.observations['observation'])
    assert np.all((expected_bits == 0) | (expected_bits == 1))

    # Exact continuation includes native sticky actions and the NumPy RNG.
    resumed = pickle.loads(pickle.dumps(env))
    resumed_collect = collector(resumed, agent, config['rollout_length'])
    key = jax.random.PRNGKey(85121)
    a1, t1, r1 = collect(learner.params, actor, ts, key)
    jax.block_until_ready(r1)
    a2, t2, r2 = resumed_collect(learner.params, actor, ts, key)
    jax.block_until_ready(r2); jax.effects_barrier()
    equal_trees((a1, t1, r1), (a2, t2, r2))
    assert env.steps == resumed.steps
    report = dict(passed=True, native=native_metadata(), native_physical_transitions=physical,
        reset_slots=resets, terminal_transitions=terminals, collector_transition_slots=5 * config['actor_streams'] * config['rollout_length'],
        warm_collector_seconds=warm_seconds, warm_collector_slots=4 * config['actor_streams'] * config['rollout_length'],
        checks=['native reward/observation/termination/sticky-action parity', 'nonphysical reset slots',
                'absorbing evaluation', '28 transitions plus bootstrap alignment', 'lossless replay checkpoint',
                'exact collector continuation including native RNG'])
    save_json(output / 'environment_verification.json', report)
    print('PREFLIGHT_VERIFIED', json.dumps(report), flush=True)
    if resume_from is not None:
        verify_resume(resume_from, config, output)


def verify_final(output):
    config = json.loads((output / 'config.json').read_text())
    result = json.loads((output / 'result.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    assert result['completed'] and result['physical_steps'] == config['training_steps'] and result['outer_updates'] == 0
    assert manifest['source_hashes'] == source_hashes() and manifest['native'] == native_metadata()
    assert weight_sha256() == result['rule_sha256'] == manifest['rule_sha256']
    for name in ('policy', 'checkpoint'):
        assert digest(output / (name + '.pkl')) == result[name + '_sha256']
    with (output / 'checkpoint.pkl').open('rb') as f: checkpoint = pickle.load(f)
    with (output / 'policy.pkl').open('rb') as f: params = pickle.load(f)
    assert checkpoint['manifest'] == manifest
    learner, _, _ = checkpoint['state']
    equal_trees(params, learner.params)
    assert checkpoint['env'].steps == config['training_steps'] and checkpoint['updates'] == result['updates']
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(learner))
    if 'resume' in manifest:
        resume = json.loads((output / 'resume_verification.json').read_text())
        assert resume['passed'] and resume['next_collection_and_update_exact']
        assert resume['checkpoint_sha256'] == manifest['resume']['checkpoint_sha256']
        assert result['resumed_from_steps'] == manifest['resume']['from_steps']
        assert result['additional_physical_steps'] == result['physical_steps'] - result['resumed_from_steps']
        assert result['updates'] > manifest['resume']['from_updates']
    agent = build(checkpoint['env'], config); act = actor_fn(agent)
    for mode in ('sampled', 'greedy', 'untrained', 'random'):
        policy = checkpoint['initial'] if mode in ('random', 'untrained') else params
        reproduced = evaluate(policy, agent, act, config, config['final_seed_start'], config['final_episodes'],
                              'sampled' if mode == 'untrained' else mode)
        assert reproduced == result['evaluation'][mode], mode
        print('REPRODUCED', mode, json.dumps(compact_score(reproduced)), flush=True)
    native = evaluate(params, agent, act, config, config['final_seed_start'], config['evaluation_batch'], verify_native=True)
    assert native['returns'] == result['evaluation']['sampled']['returns'][:config['evaluation_batch']]
    assert native['lengths'] == result['evaluation']['sampled']['lengths'][:config['evaluation_batch']]
    proof = dict(passed=True, physical_steps=result['physical_steps'], updates=result['updates'], seed=config['seed'],
        reproduced_final_evaluations=True, native_policy_episodes=native['episodes'], native_policy_trajectories_match=True,
        rule_sha256=result['rule_sha256'], policy_sha256=result['policy_sha256'], checkpoint_sha256=result['checkpoint_sha256'],
        device=jax.devices()[0].device_kind)
    save_json(output / 'verification.json', proof)
    render_report(output, config, result)
    print('FINAL_VERIFIED', json.dumps(proof), flush=True)


def render_report(output, config, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = json.loads((output / 'progress.json').read_text())
    controls = json.loads((output / 'controls_development.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = [r['physical_steps'] / 1e6 for r in history]
    for ax, metric, label in zip(axes, ('mean_return', 'median_return'), ('Mean episode score', 'Median episode score')):
        ax.plot(xs, [r['evaluation'][metric] for r in history], marker='o', label='Trained agent')
        for name, control in controls.items(): ax.axhline(control[metric], linestyle='--', label=name)
        ax.set(xlabel='Physical training actions (millions)', ylabel=label)
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Original Disco103 · native MinAtar Asterix · seed 0 · 32 development episodes')
    fig.tight_layout(); fig.savefig(output / 'learning_curves.png', dpi=160); plt.close(fig)
    rows = []
    budget = f"{result['physical_steps'] / 1e6:g}M"
    for name, mode in [('Uniform random', 'random'), ('Untrained seed 0', 'untrained'),
                       (f'Disco103 sampled at {budget}', 'sampled'), (f'Disco103 greedy at {budget}', 'greedy')]:
        v = result['evaluation'][mode]
        rows.append(f"| {name} | {v['mean_return']:.3f} | {v['median_return']:.1f} | {v['mean_length']:.1f} | {v['capped_episodes']} |")
    continuation = ''
    if 'resumed_from_steps' in result:
        resume = json.loads((output / 'resume.json').read_text())
        previous = resume['previous_evaluation']
        continuation = f"\nThis run continued the complete {result['resumed_from_steps']:,}-action checkpoint for {result['additional_physical_steps']:,} additional actions. Agent/target parameters, optimizer, learner state, environment and replay RNGs, replay contents and counters were restored. The original run's {resume['prior_tail_moves']} final partial-collection actions remain counted and unreplayed. A full collection and learner update reproduced exactly after serialization. [Continuation proof](resume_verification.json).\n\n| Policy | At {result['resumed_from_steps'] / 1e6:g}M | At {budget} |\n|---|---:|---:|\n" + '\n'.join(f"| {mode} | {previous[mode]['mean_return']:.3f} | {result['evaluation'][mode]['mean_return']:.3f} |" for mode in ('sampled', 'greedy')) + '\n'
    text = f'''# Original Disco103 on MinAtar Asterix

Seed 0 trained from scratch for exactly {result['physical_steps']:,} physical game actions and {result['updates']:,} agent updates on Runpod. The released Disco103 rule stayed frozen, with zero outer updates and no learned intrinsic rewards. Primary performance is mean episode score under the sampled policy.
{continuation}

| Policy | Mean score | Median score | Mean episode length | Capped episodes |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Each final row uses {config['final_episodes']} fixed episode seeds, starting at {config['final_seed_start']}, which were not used in training or development evaluation. Scores measure the same Asterix distribution, not transfer to a new game. There is one training seed; episode variation does not establish variation across independent training runs. The evaluation-only safety cap is {config['evaluation_episode_cap']:,} actions per episode; any capped return is a partial score. Training uses native termination without a time limit.

![Learning curves](learning_curves.png)

The game uses unmodified upstream MinAtar at commit `{config['minatar_commit']}`: all six actions, sticky-action probability 0.1, difficulty ramping enabled, native +1 treasure rewards, enemy collision termination and native 10×10×4 binary observations including direction trails. No frame stacking, reward clipping, shaping or action-repeat wrapper was added. Native environment transitions run on the Runpod host CPU; policy and learner computations run on its GPU. Ordered callbacks connect the native engine to the compiled rollout.

The released MLP512×512/action-model LSTM128, heads, optimizer and learning rate 0.0003 are unchanged. Two actor streams collect 28 transitions plus one bootstrap observation. Uniform FIFO replay holds 1,024 trajectories and samples 64; there is one agent update per collection after warm-up. Explicit LAST-to-FIRST reset slots and all evaluations are excluded from the training budget. The final {result['tail_moves']} physical actions form a partial collection that was counted but not replayed.

Preflight checks compared the adapter with native MinAtar, checked terminal/reset alignment and absorbing evaluation, and reproduced a collector continuation including environment RNG and replay sampling. The saved policy and full checkpoint were reloaded; all final sampled, greedy, untrained and random scores reproduced exactly. A further native execution matched the first 32 sampled-policy trajectories. [Preflight proof](environment_verification.json) · [Final verification](verification.json) · [Settings and source hashes](manifest.json).
'''
    (output / 'REPORT.md').write_text(text)


def main():
    faulthandler.enable(); faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    assert jax.devices()[0].platform == 'gpu', 'Run verification on Runpod GPU'
    if args.preflight: preflight(json.loads(args.config.read_text()), args.output, args.resume_from)
    else: verify_final(args.output)


if __name__ == '__main__':
    main()
