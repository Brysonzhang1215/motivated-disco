"""Reopen a capped Asterix discovery lifetime and audit the resulting checkpoint on Runpod."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import numpy as np

from asterix_debug_reward import diagnose
from disco_experiments.asterix_intrinsic import IntrinsicEngine, LifetimeRunner, manifest, tree_digest
from disco_experiments.asterix_train import build
from disco_experiments.asterix_verify import equal_trees
from disco_experiments.doorkey_train import digest, save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.release_train import atomic_pickle


def read_pickle(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def read_json(path):
    return json.loads(path.read_text())


def encoded(value):
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def verify_first_replay_chunk(engine, models, saved_life):
    # Exercise the production collector on a disposable copy, including the first
    # stored sequence from each stream. The actual run keeps its own RNG and env.
    life = pickle.loads(encoded(saved_life))
    runner = LifetimeRunner(engine, jax.device_put(models), life)
    replay = life['replay']
    streams = engine.config['actor_streams']
    indices = (replay.cursor + np.arange(streams)) % replay.capacity
    burn = engine.config['replay_burn_in']
    start_steps = runner.env.steps
    runner.warmup()
    assert runner.env.steps == start_steps
    raw, active, online = runner.collect_chunk()
    data, memory = replay.sample_indices(indices)
    equal_trees(memory, saved_life['state'].reward_memory)
    assert not data.discounts[:burn].any()
    equal_trees(jax.tree.map(lambda x: x[burn:], data), raw)
    relabelled, end_memory = engine.label(models.reward.params, data, memory, data.discounts[:-1] > 0)
    actual = np.asarray(relabelled.rewards[burn + 1:])
    expected = np.asarray(online.rewards[1:])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(end_memory), np.asarray(runner.state.reward_memory), rtol=0, atol=1e-6)
    assert runner.env.steps - start_steps == int(np.asarray(active).sum())
    return dict(streams=streams, masked_burn_in=burn, max_reward_error=float(np.max(abs(actual - expected))),
                validation_only_actions=runner.env.steps - start_steps)


def reopen(parent, output, target):
    if (output / 'checkpoint.pkl').exists():
        raise FileExistsError('A discovery checkpoint already exists at the destination')
    old = read_pickle(parent / 'checkpoint.pkl')
    snap = read_pickle(parent / 'lifetime_0.pkl')
    result = read_json(parent / 'result.json')
    assert read_json(parent / 'verification.json')['passed']
    assert digest(parent / 'checkpoint.pkl') == result['checkpoint_sha256']
    assert old['manifest'] == read_json(parent / 'manifest.json')
    config = old['manifest']['config']
    start = result['physical_steps']
    assert old['life'] is None and old['completed_lifetimes'] == [snap['summary']] == result['completed_lifetimes']
    assert config['lifetimes'] == 1 and result['completed'] and config['mean_raw_penalty'] == 1e-5
    assert start == config['lifetime_steps'] == config['discovery_steps'] < target <= config['lifetime_bootstrap_horizon']
    config = config | dict(discovery_steps=target, lifetime_steps=target, checkpoint_selection=f'final_mean_penalty_{target}')
    new_meta = manifest(config, 'discovery')
    assert new_meta == old['manifest'] | {'config': config}
    life, models = snap['life'], old['models']
    equal_trees(models, snap['models'])
    assert life['env'].steps == start and life['windows'] == result['meta_updates']
    assert life['updates'] == result['agent_updates'] and life['replay'].size == config['replay_capacity']
    assert life['warmup_steps'] + life['query_steps'] + life['support_steps'] == start
    assert tree_digest(models.reward.params) == result['reward_digest']
    assert tree_digest(models.lifetime.params) == result['lifetime_digest']
    assert tree_digest(life['state'].learner.params) == snap['summary']['final_agent_digest']
    engine = IntrinsicEngine(build(life['env'], config), config)
    verify_frozen_rule(models, engine.eta)
    # The exact-budget tail advanced the game and reward LSTM past the last
    # complete chunk. Give the next replay entry its real boundary memory and
    # an inactive burn-in, then let the ordinary overlapping chunks resume.
    resumed_life = life | dict(previous=None, previous_memory=life['state'].reward_memory)
    seam = verify_first_replay_chunk(engine, models, resumed_life)
    child = old | dict(manifest=new_meta, life=resumed_life, completed_lifetimes=[])
    output.mkdir(parents=True, exist_ok=True)
    candidate = output / 'reopened.pkl'
    atomic_pickle(candidate, child)
    restored = read_pickle(candidate)
    for key in ('models', 'initial_models'):
        equal_trees(old[key], restored[key])
    for key in ('history', 'seconds', 'evaluation_actions'):
        assert restored[key] == old[key]
    assert restored['manifest'] == new_meta and restored['completed_lifetimes'] == []
    for key, value in life.items():
        if key not in ('previous', 'previous_memory'):
            assert encoded(value) == encoded(restored['life'][key]), key
    assert restored['life']['previous'] is None
    equal_trees(restored['life']['previous_memory'], life['state'].reward_memory)
    receipt = dict(passed=True, resumed_at=start, target=target, parent_checkpoint_sha256=result['checkpoint_sha256'],
                   parent_lifetime_sha256=digest(parent / 'lifetime_0.pkl'), rule_sha256=new_meta['rule_sha256'],
                   parent_agent_digest=snap['summary']['final_agent_digest'], parent_reward_digest=result['reward_digest'],
                   parent_value_digest=result['lifetime_digest'], meta_updates=life['windows'], agent_updates=life['updates'],
                   full_replay_size=life['replay'].size, replay_cursor=life['replay'].cursor,
                   previous_history_and_all_optimizer_rng_and_game_states_verified=True,
                   first_replay_chunk=seam, seed=config['seed'], mean_raw_penalty=config['mean_raw_penalty'],
                   checkpoint_sha256=digest(candidate), converter_sha256=digest(Path(__file__)))
    save_json(output / 'config.json', config)
    save_json(output / 'resume_provenance.json', receipt)
    candidate.replace(output / 'checkpoint.pkl')
    return receipt


def review(parent, output):
    probe = diagnose(parent / 'lifetime_0.pkl', output / 'lifetime_0.pkl', output / 'checkpoint.pkl', compare_mean=True)
    config = read_json(output / 'config.json')
    saved = read_pickle(output / 'lifetime_0.pkl')
    replay = saved['life']['replay']
    engine = IntrinsicEngine(build(saved['life']['env'], config), config)
    burn = config['replay_burn_in']
    valid_count, positive, negative = 0, 0, 0
    for offset in range(0, replay.size, 16):
        batch, memory = replay.sample_indices(np.arange(offset, min(offset + 16, replay.size)))
        valid = batch.discounts[:-1] > 0
        labelled, _ = engine.label(saved['models'].reward.params, batch, memory, valid)
        values = np.asarray(labelled.rewards[burn + 1:])[valid[burn:]]
        valid_count += values.size
        positive += int((values > 0.99).sum())
        negative += int((values < -0.99).sum())
    assert valid_count == probe['stats']['warm_learning']['count']
    probe['saturation'] = dict(count=valid_count, above_positive_099=positive, below_negative_099=negative,
                               fraction=(positive + negative) / valid_count)
    save_json(output.parent / 'replay_probe.json', probe)
    return dict(steps=probe['physical_steps'], replay=probe['stats']['warm_learning'], saturation=probe['saturation'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('reopen', 'review'))
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target', type=int)
    args = parser.parse_args()
    if args.phase == 'reopen' and args.target is None:
        parser.error('reopen requires --target')
    assert len(jax.devices('gpu')) == 1 and '4090' in jax.devices()[0].device_kind
    proof = reopen(args.parent, args.output, args.target) if args.phase == 'reopen' else review(args.parent, args.output)
    print(json.dumps(proof), flush=True)
