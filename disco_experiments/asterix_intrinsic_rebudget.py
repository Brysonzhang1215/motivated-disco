"""Copy a full discovery checkpoint into a new, explicitly budgeted experiment.

All checkpoint/model operations run on Runpod. Changing the number of complete
lifetimes preserves the agent, both outer optimizers, replay, memories and RNGs.
The parent experiment is immutable; final-agent training uses a separate state.
"""
import argparse
import json
import pickle
from pathlib import Path
import shutil
import tarfile

import jax

from disco_experiments.asterix_env import AsterixBatch
from disco_experiments.asterix_train import build
from disco_experiments.asterix_intrinsic import IntrinsicEngine, LifetimeRunner, manifest, tree_digest
from disco_experiments.asterix_verify import equal_trees
from disco_experiments.doorkey_train import digest, save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.release_train import atomic_pickle


BUDGET_FIELDS = {'discovery_steps', 'lifetimes', 'checkpoint_selection'}


def core_bytes(checkpoint):
    return pickle.dumps({k: v for k, v in checkpoint.items()
                         if k not in ('manifest', 'budget_lineage')}, protocol=pickle.HIGHEST_PROTOCOL)


def rebudget(config, output, parent, parent_source, parent_source_sha256, *, allow_report_change=False):
    assert jax.devices()[0].platform == 'gpu', 'Checkpoint work runs on Runpod'
    assert not (output / 'checkpoint.pkl').exists(), 'Never overwrite an existing experiment'
    assert digest(parent_source) == parent_source_sha256
    with (parent / 'checkpoint.pkl').open('rb') as f:
        saved = pickle.load(f)
    old_meta = saved['manifest']
    assert old_meta == json.loads((parent / 'manifest.json').read_text())
    old_config = old_meta['config']
    with tarfile.open(parent_source) as archive:
        import hashlib
        for name, expected in old_meta['source_hashes'].items():
            member = archive.getmember(name)
            assert member.isfile()
            assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == expected, name
    new_meta = manifest(config, 'discovery')
    changed_config = {k for k in set(old_config) | set(config) if old_config.get(k) != config.get(k)}
    assert changed_config <= BUDGET_FIELDS, changed_config
    assert config['discovery_steps'] == config['lifetimes'] * config['lifetime_steps']
    assert old_config['discovery_steps'] == old_config['lifetimes'] * old_config['lifetime_steps']
    for key in set(old_meta) | set(new_meta):
        if key not in ('config', 'source_hashes'):
            assert old_meta.get(key) == new_meta.get(key), key
    changed_source = {k for k in set(old_meta['source_hashes']) | set(new_meta['source_hashes'])
                      if old_meta['source_hashes'].get(k) != new_meta['source_hashes'].get(k)}
    allowed = {'disco_experiments/asterix_intrinsic_verify.py'} if allow_report_change else set()
    assert changed_source <= allowed, changed_source
    physical_steps = sum(x['physical_steps'] for x in saved['completed_lifetimes'])
    if saved['life'] is not None:
        physical_steps += saved['life']['env'].steps
        assert len(saved['completed_lifetimes']) < config['lifetimes']
    assert physical_steps <= config['discovery_steps']
    assert len(saved['completed_lifetimes']) <= config['lifetimes']
    engine = IntrinsicEngine(build(AsterixBatch([86000, 86001]), config), config)
    verify_frozen_rule(saved['models'], engine.eta)
    original_core = core_bytes(saved)
    parent_sha = digest(parent / 'checkpoint.pkl')
    record = dict(parent_checkpoint_sha256=parent_sha, parent_source_sha256=parent_source_sha256,
                  retained_physical_steps=physical_steps, old_discovery_steps=old_config['discovery_steps'],
                  new_discovery_steps=config['discovery_steps'], lifetime_steps=config['lifetime_steps'],
                  changed_config_fields=sorted(changed_config), changed_source_files=sorted(changed_source),
                  reward_digest=tree_digest(saved['models'].reward.params),
                  lifetime_digest=tree_digest(saved['models'].lifetime.params),
                  checkpoint_converter_sha256=digest(Path(__file__)))
    saved['manifest'] = new_meta
    saved['budget_lineage'] = saved.get('budget_lineage', []) + [record]
    assert core_bytes(saved) == original_core
    output.mkdir(parents=True, exist_ok=True)
    atomic_pickle(output / 'checkpoint.pkl', saved)
    with (output / 'checkpoint.pkl').open('rb') as f:
        restored = pickle.load(f)
    assert core_bytes(restored) == original_core, 'Numerical state or RNG was changed'
    assert restored['manifest'] == new_meta
    archive_dir = output / 'parent_provenance'
    archive_dir.mkdir()
    for name in ('checkpoint.pkl', 'manifest.json', 'config.json'):
        shutil.copyfile(parent / name, archive_dir / name)
        assert digest(parent / name) == digest(archive_dir / name)
    shutil.copyfile(parent_source, archive_dir / 'source_verified.tgz')
    assert digest(archive_dir / 'source_verified.tgz') == parent_source_sha256
    for completed in saved['completed_lifetimes']:
        name = f"lifetime_{completed['index']}.pkl"
        shutil.copyfile(parent / name, output / name)
        assert digest(parent / name) == digest(output / name)
    save_json(output / 'manifest.json', new_meta)
    save_json(output / 'config.json', config)
    record.update(passed=True, full_numerical_state_and_rng_preserved=True,
                  checkpoint_sha256=digest(output / 'checkpoint.pkl'),
                  completed_lifetimes=len(saved['completed_lifetimes']),
                  active_lifetime_preserved=saved['life'] is not None)
    save_json(output / 'resume_provenance.json', record)
    return record


def verify_continuation(config, parent, destination):
    """A budget change must preserve the next actual ten-update meta window."""
    with (parent / 'checkpoint.pkl').open('rb') as f:
        original = pickle.load(f)
    with (destination / 'checkpoint.pkl').open('rb') as f:
        changed = pickle.load(f)
    assert core_bytes(original) == core_bytes(changed)
    engine = IntrinsicEngine(build(AsterixBatch([86000, 86001]), config), config)
    states = []
    for checkpoint in (original, changed):
        assert checkpoint['life'] is not None
        runner = LifetimeRunner(engine, jax.device_put(checkpoint['models']), checkpoint['life'])
        runner.window(config['lifetime_steps'])
        states.append((runner.snapshot(), jax.device_get(runner.models)))
    equal_trees(states[0][0]['state'], states[1][0]['state'])
    equal_trees(states[0][1], states[1][1])
    for name in ('env', 'replay'):
        assert pickle.dumps(states[0][0][name]) == pickle.dumps(states[1][0][name])
    proof = dict(passed=True, next_full_meta_window_exact=True, frozen_rule_verified=True,
                 validation_actions_excluded_from_discovery=True)
    save_json(destination / 'resume_verification.json', proof)
    return proof


def verify_extension(config, output, source, source_sha256):
    """Two completed lifetimes plus two resumed ones equal four uninterrupted ones."""
    from disco_experiments.asterix_intrinsic_discover import discover
    parent = output / 'smoke_discovery'
    smoke = json.loads((parent / 'config.json').read_text())
    extended = smoke | dict(lifetimes=4, discovery_steps=4 * smoke['lifetime_steps'],
                            checkpoint_selection='preflight_extended')
    resumed = output / 'smoke_extended'
    rebudget(extended, resumed, parent, source, source_sha256)
    discover(extended, resumed, None)
    uninterrupted = output / 'smoke_uninterrupted'
    discover(extended, uninterrupted, None)
    with (resumed / 'checkpoint.pkl').open('rb') as f:
        a = pickle.load(f)
    with (uninterrupted / 'checkpoint.pkl').open('rb') as f:
        b = pickle.load(f)
    equal_trees(a['models'], b['models'])
    equal_trees(a['initial_models'], b['initial_models'])
    assert a['life'] is b['life'] is None
    assert a['completed_lifetimes'] == b['completed_lifetimes']
    assert a['evaluation_actions'] == b['evaluation_actions']
    proof = dict(passed=True, completed_lifetimes_extended_from=2, completed_lifetimes_extended_to=4,
                 same_reward_value_and_optimizer_states_as_uninterrupted=True,
                 completed_lifetime_summaries_exact=True,
                 validation_actions_excluded_from_discovery=True)
    save_json(output / 'extension_verification.json', proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'output', 'parent-source'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--parent-source-sha256', required=True)
    parser.add_argument('--allow-report-change', action='store_true')
    parser.add_argument('--verify-continuation', action='store_true')
    parser.add_argument('--verify-extension', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.verify_extension:
        print('EXTENSION_VERIFIED', json.dumps(verify_extension(
            config, args.output, args.parent_source, args.parent_source_sha256)), flush=True)
    else:
        result = rebudget(config, args.output, args.parent, args.parent_source,
                          args.parent_source_sha256, allow_report_change=args.allow_report_change)
        print('BUDGET_CHANGED', json.dumps(result), flush=True)
        if args.verify_continuation:
            print('CONTINUATION_VERIFIED', json.dumps(verify_continuation(config, args.parent, args.output)), flush=True)


if __name__ == '__main__':
    main()
