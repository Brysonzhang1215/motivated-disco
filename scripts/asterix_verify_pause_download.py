"""Verify the first-lifetime download on the Mac without loading a model."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from asterix_intrinsic_download_verify import read, safe_members, sha256


def verify(archive_path, receipt_path, experiment):
    receipt = read(receipt_path)
    assert receipt['bytes'] == archive_path.stat().st_size and receipt['sha256'] == sha256(archive_path)
    assert receipt['durable_copy_verified'] and receipt['steps'] == 100_000_000
    assert receipt['final_agent_training_steps'] == 0
    prefix = 'pause_after_lifetime_1'
    destination = experiment / prefix
    expected = read(experiment.parents[1] / 'configs/intrinsic_asterix_200m.json')
    with tempfile.TemporaryDirectory(prefix='.pause-download-', dir=experiment) as temp:
        incoming = Path(temp) / prefix
        with tarfile.open(archive_path) as archive:
            for member in safe_members(archive, prefix):
                target = Path(temp) / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as original, target.open('wb') as output:
                    shutil.copyfileobj(original, output)
        entries = read(incoming / 'SHA256SUMS.json')
        files = {p.relative_to(incoming).as_posix() for p in incoming.rglob('*') if p.is_file()}
        assert files == set(entries) | {'SHA256SUMS.json'}
        assert len(entries) == receipt['files_verified']
        for name, audit in entries.items():
            path = incoming / name
            assert path.stat().st_size == audit['bytes'] and sha256(path) == audit['sha256'], name
        paused = read(incoming / 'verification.json')
        assert paused['passed'] and paused['phase'] == 'paused_after_first_lifetime'
        assert (paused['physical_steps'], paused['target'], paused['completed_lifetimes'],
                paused['next_lifetime_index'], paused['final_agent_training_steps']) == (100_000_000, 200_000_000, 1, 1, 0)
        assert paused['frozen_rule_verified'] and paused['rule_outer_updates'] == 0
        assert paused['optimizer_states_verified']
        result = read(incoming / 'first_lifetime/result.json')
        proof = read(incoming / 'first_lifetime/verification.json')
        assert result['completed'] and result['physical_steps'] == 100_000_000 and result['lifetimes'] == 1
        assert proof['passed'] and proof['budget_accounting_exact'] and proof['rule_parameters_bitwise_frozen']
        assert result['trainable_outer_networks'] == ['intrinsic_reward', 'lifetime_value']
        assert paused['reward_digest'] == result['reward_digest'] and paused['value_digest'] == result['lifetime_digest']
        assert paused['release_rule_sha256'] == result['rule_sha256'] == 'dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
        life, = result['completed_lifetimes']
        assert life['index'] == 0 and life['physical_steps'] == 100_000_000
        assert life['warmup_steps'] + life['support_steps'] + life['query_steps'] == 100_000_000
        assert life['agent_updates'] == life['meta_updates'] * expected['inner_steps']
        assert read(incoming / 'discovery/config.json') == expected
        intermediate = read(incoming / 'first_lifetime/config.json')
        assert intermediate == dict(expected, lifetimes=1, discovery_steps=100_000_000,
                                    checkpoint_selection='first_lifetime_checkpoint')
        assert read(incoming / 'discovery/manifest.json')['config'] == expected
        provenance = read(incoming / 'discovery/boundary_provenance.json')
        assert provenance['full_numerical_state_and_rng_preserved'] and provenance['completed_lifetimes'] == 1
        assert not provenance['active_lifetime_preserved']
        assert paused['resume_checkpoint_sha256'] == entries['discovery/checkpoint.pkl']['sha256'] == provenance['checkpoint_sha256']
        assert paused['lifetime_snapshot_sha256'] == entries['discovery/lifetime_0.pkl']['sha256']
        assert result['discovery_sha256'] == entries['first_lifetime/discovery.pkl']['sha256']
        assert result['checkpoint_sha256'] == entries['first_lifetime/checkpoint.pkl']['sha256']
        assert entries['source_verified.tgz']['sha256'] == read(experiment / 'runpod.json')['source_archive_sha256']
        history = read(incoming / 'discovery/progress.json')
        assert history[-1]['physical_steps'] == 100_000_000 and history[-1]['lifetime'] == 0
        assert all(row['lifetime'] == 0 for row in history)
        assert paused['development_mean'] == history[-1]['evaluation']['mean_return']
        assert paused['development_median'] == history[-1]['evaluation']['median_return']
        destination.mkdir(exist_ok=True)
        for name in sorted(files):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(incoming / name, target)
        shutil.copyfile(receipt_path, destination / 'archive_receipt.json')
        verification = dict(passed=True, archive_sha256=receipt['sha256'], archive_bytes=receipt['bytes'],
                            files_verified=len(entries), physical_steps=paused['physical_steps'],
                            final_agent_training_steps=0, resume_checkpoint_sha256=paused['resume_checkpoint_sha256'],
                            downloaded_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (destination / 'download_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
        return verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'receipt', 'experiment'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.receipt, args.experiment)))
