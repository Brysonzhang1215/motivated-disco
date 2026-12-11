"""Verify downloaded artifacts without loading or executing a model on the Mac."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def safe_members(archive, prefix):
    members, seen = archive.getmembers(), set()
    for member in members:
        parts = PurePosixPath(member.name).parts
        assert member.isfile(), f'Non-regular archive entry: {member.name}'
        assert len(parts) > 1 and parts[0] == prefix and '..' not in parts
        assert not member.name.startswith('/') and member.name not in seen
        seen.add(member.name)
    assert sum(m.size for m in members) < 20 * 1024**3, 'Unexpected artifact size'
    return members


def verify(archive_path, receipt_path, destination, baseline):
    receipt = read(receipt_path)
    assert receipt['bytes'] == archive_path.stat().st_size
    assert receipt['sha256'] == sha256(archive_path)
    assert receipt['durable_copies_verified'] is True
    local_meta = read(destination / 'runpod.json')
    expected_config = read(destination.parents[1] / local_meta.get('config_path', 'configs/intrinsic_asterix_400m.json'))
    discovery_steps = expected_config['discovery_steps']
    training_steps = expected_config['training_steps']
    lifetimes = expected_config['lifetimes']
    lifetime_steps = expected_config['lifetime_steps']
    assert local_meta['discovery_steps'] == discovery_steps
    assert local_meta['training_steps'] == training_steps
    prefix = destination.name
    with tempfile.TemporaryDirectory(prefix='.intrinsic-download-', dir=destination.parent) as temporary:
        with tarfile.open(archive_path) as archive:
            members = safe_members(archive, prefix)
            for member in members:
                target = Path(temporary) / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open('wb') as out:
                    shutil.copyfileobj(source, out)
        incoming = Path(temporary) / prefix
        checks = read(incoming / 'SHA256SUMS.json')
        actual = {p.relative_to(incoming).as_posix() for p in incoming.rglob('*') if p.is_file()}
        assert actual == set(checks) | {'SHA256SUMS.json'}
        for name, expected in checks.items():
            path = incoming / name
            assert path.stat().st_size == expected['bytes'], name
            assert sha256(path) == expected['sha256'], name
        assert int((incoming / 'exit_code').read_text()) == receipt['exit_code']
        assert sha256(incoming / 'source_verified.tgz') == local_meta['source_archive_sha256']
        assert read(incoming / 'launch.json') == read(destination / 'launch.json')
        assert read(incoming / 'preflight/intrinsic_preflight.json') == read(destination / 'intrinsic_preflight.json')

        successful = receipt['exit_code'] == 0
        if successful:
            discovered = read(incoming / 'discovery/result.json')
            trained = read(incoming / 'training/result.json')
            discovery_proof = read(incoming / 'discovery/verification.json')
            final_proof = read(incoming / 'training/verification.json')
            comparison = read(incoming / 'training/comparison.json')
            config = read(incoming / 'training/config.json')
            meta = read(incoming / 'training/manifest.json')
            discovery_meta = read(incoming / 'discovery/manifest.json')
            assert discovered['completed'] and discovered['physical_steps'] == discovery_steps
            assert discovered['lifetimes'] == lifetimes and discovered['lifetime_steps'] == lifetime_steps
            assert discovered['rule_outer_updates'] == 0
            assert discovered['trainable_outer_networks'] == ['intrinsic_reward', 'lifetime_value']
            assert len(discovered['completed_lifetimes']) == lifetimes
            initial_digests = set()
            for index, life in enumerate(discovered['completed_lifetimes']):
                assert life['index'] == index and life['physical_steps'] == lifetime_steps
                assert life['agent_updates'] == life['meta_updates'] * expected_config['inner_steps']
                assert life['warmup_steps'] + life['support_steps'] + life['query_steps'] == lifetime_steps
                assert life['collections'] == life['warmup_collections'] + life['agent_updates'] + life['deferred_query_updates']
                initial_digests.add(life['initial_agent_digest'])
            assert len(initial_digests) == lifetimes
            assert discovery_proof['passed'] and discovery_proof['rule_parameters_bitwise_frozen']
            assert discovery_proof['budget_accounting_exact'] and discovery_proof['only_reward_and_lifetime_trainable']
            assert trained['completed'] and trained['physical_steps'] == training_steps and trained['seed'] == 0
            assert trained['outer_updates'] == 0 and trained['discovery_steps'] == discovery_steps
            assert final_proof['passed'] and final_proof['fresh_seed0_initialization_verified']
            assert final_proof['frozen_rule_verified'] and final_proof['frozen_reward_verified']
            assert final_proof['same_agent_settings'] and final_proof['reproduced_final_evaluations']
            assert final_proof['native_policy_trajectories_match']
            assert config == read(incoming / 'discovery/config.json')
            assert config == expected_config
            assert meta['source_hashes'] == discovery_meta['source_hashes']
            assert meta['source_hashes'] == read(incoming / 'preflight/intrinsic_preflight.json')['source_hashes']
            with tarfile.open(incoming / 'source_verified.tgz') as source:
                for name, expected in meta['source_hashes'].items():
                    entry = source.getmember(name)
                    assert entry.isfile()
                    assert hashlib.sha256(source.extractfile(entry).read()).hexdigest() == expected, name
            assert read(incoming / 'training/agent_settings.json') == read(baseline / 'agent_settings.json')
            original = read(baseline / 'result.json')
            assert comparison['baseline_result_sha256'] == sha256(baseline / 'result.json')
            assert comparison['seed'] == 0 and comparison['training_steps_per_agent'] == training_steps
            assert comparison['intrinsic_discovery_steps'] == discovery_steps and comparison['final_episodes'] == 256
            assert trained['reward_digest'] == discovered['reward_digest'] == meta['reward_digest']
            assert trained['rule_sha256'] == discovered['rule_sha256'] == original['rule_sha256']
            for directory, result, names in [('training', trained, ('policy', 'checkpoint')),
                                             ('discovery', discovered, ('discovery', 'checkpoint'))]:
                for name in names:
                    assert sha256(incoming / directory / (name + '.pkl')) == result[name + '_sha256']
            for mode in ('sampled', 'greedy'):
                assert comparison['intrinsic'][mode] == trained['evaluation'][mode]
                assert comparison['original'][mode]['episodes'] == 256
                assert comparison['original'][mode]['seed_start'] == 3_000_000
                if comparison['original_reproduced']:
                    assert comparison['original'][mode] == original['evaluation'][mode]
            for mode in ('untrained', 'random'):
                assert trained['evaluation'][mode] == original['evaluation'][mode]

        for path in incoming.rglob('*'):
            if path.is_file():
                target = destination / path.relative_to(incoming)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                assert sha256(target) == sha256(path)
        shutil.copyfile(receipt_path, destination / 'archive_receipt.json')
        proof = dict(passed=successful, integrity_verified=True, exit_code=receipt['exit_code'],
            checked_files=len(checks), archive_sha256=receipt['sha256'], archive_bytes=receipt['bytes'],
            downloaded_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            no_model_execution_on_mac=True)
        if successful:
            proof.update(discovery_steps=discovery_steps, training_steps=training_steps,
                frozen_rule_verified=True, frozen_reward_verified=True,
                original_reproduced=comparison['original_reproduced'])
        (destination / 'download_verification.json').write_text(json.dumps(proof, indent=2) + '\n')
        return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'receipt', 'destination', 'baseline'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.receipt, args.destination, args.baseline)))
