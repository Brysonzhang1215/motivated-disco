"""Read back the pilot and compare saved native scores without running a model."""
import argparse
import json
import statistics
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from asterix_intrinsic_download_verify import read, sha256


def verify(archive, expected_hash, destination):
    assert sha256(archive) == expected_hash
    destination = destination.resolve()
    project = destination.parents[1]
    config = read(project / 'configs/intrinsic_asterix_mean_penalty_10m.json')
    reference = project / 'results/disco103_asterix_10m'
    original = read(reference / 'result.json')
    source = read(destination / 'source_receipt.json')
    assert sha256(destination / 'source_overlay.tgz') == source['overlay_sha256']
    old = project / 'results/intrinsic_asterix_200m/pause_after_lifetime_1'
    assert sha256(old / 'source_verified.tgz') == source['parent_source_sha256']

    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            assert len({m.name for m in members}) == len(members)
            assert sum(m.size for m in members) < 3 * 1024**3
            for m in members:
                p = PurePosixPath(m.name)
                assert m.isfile() or m.isdir()
                assert p.parts and not p.is_absolute() and '..' not in p.parts
            bundle.extractall(root, filter='data')
        entries = {}
        for line in (root / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ', 1)
            assert name not in entries and (root / name).resolve().is_relative_to(root)
            assert digest == sha256(root / name), name
            entries[name] = digest
        conditions = ('learned', 'constant')
        for directory in ('discovery', *conditions):
            assert read(root / directory / 'config.json') == config
            for path in (root / directory).rglob('*'):
                if path.is_file() and path.name != '.lock':
                    assert str(path.relative_to(root)) in entries
        discovery = read(root / 'discovery/result.json')
        assert read(root / 'preflight.json')['passed']
        assert read(root / 'discovery/verification.json')['passed']
        assert discovery['rule_outer_updates'] == 0
        assert discovery['physical_steps'] == config['discovery_steps']
        assert discovery['discovery_sha256'] == entries['discovery/discovery.pkl']
        assert discovery['rule_sha256'] == original['rule_sha256']
        probe = read(root / 'replay_probe.json')
        assert probe['frozen_rule_verified'] and probe['steps_advanced'] == 0
        assert probe['reward_digest'] == discovery['reward_digest']
        results = {}
        reevaluated = None
        for name in conditions:
            group = root / name
            result, proof, manifest = [read(group / file) for file in
                                       ('result.json', 'verification.json', 'manifest.json')]
            assert proof['passed'] and proof['fresh_seed0_initialization_verified']
            assert proof['frozen_rule_verified'] and proof['frozen_reward_verified']
            assert proof['native_policy_trajectories_match'] and proof['reproduced_final_evaluations']
            comparison = read(group / 'comparison.json')
            if reevaluated is not None:
                assert comparison['original'] == reevaluated
            reevaluated = comparison['original']
            assert result['outer_updates'] == 0 and result['physical_steps'] == config['training_steps']
            assert result['discovery_sha256'] == discovery['discovery_sha256']
            assert result['rule_sha256'] == discovery['rule_sha256']
            assert result['reward_digest'] == discovery['reward_digest']
            assert result['lifetime_digest'] == discovery['lifetime_digest']
            assert manifest['baseline_result_sha256'] == sha256(reference / 'result.json')
            if name == 'constant':
                assert proof['verified_constant_reward'] == manifest['constant_reward'] == probe['mean_matched_constant']
            else:
                assert 'constant_reward' not in manifest
            for file in ('policy', 'checkpoint'):
                assert result[file + '_sha256'] == entries[name + '/' + file + '.pkl']
            for mode in ('untrained', 'random'):
                assert result['evaluation'][mode] == original['evaluation'][mode]
            results[name] = result
        results['original'] = {'evaluation': reevaluated}
        assert results['learned']['fresh_initial_agent_digest'] == results['constant']['fresh_initial_agent_digest']
        scores, paired = {}, {}
        for name, result in results.items():
            scores[name] = {}
            for mode in ('sampled', 'greedy'):
                e = result['evaluation'][mode]
                assert len(e['returns']) == config['final_episodes'] == e['episodes']
                assert statistics.mean(e['returns']) == e['mean_return']
                scores[name][mode] = dict(mean=e['mean_return'], median=e['median_return'])
        for mode in ('sampled', 'greedy'):
            learned = results['learned']['evaluation'][mode]['returns']
            constant = results['constant']['evaluation'][mode]['returns']
            differences = [x-y for x,y in zip(learned, constant, strict=True)]
            paired[mode] = dict(mean_difference=statistics.mean(differences),
                                wins=sum(x > 0 for x in differences), ties=differences.count(0),
                                losses=sum(x < 0 for x in differences))
        history = read(root / 'discovery/progress.json')
        old_history = read(old / 'discovery/progress.json')[:len(history)]
        discovery_scores = {}
        for label, rows in [('penalty', history), ('unpenalized', old_history)]:
            discovery_scores[label] = [dict(steps=r['physical_steps'], game_score=r['evaluation']['mean_return'],
                reward_mean=r['metrics']['intrinsic_mean'], reward_std=r['metrics']['intrinsic_std'],
                saturated_fraction=r['metrics']['intrinsic_saturated_fraction']) for r in rows]
        summary = dict(passed=True, archive_sha256=expected_hash, checked_files=len(entries),
            seed=config['seed'], costed_steps=config['discovery_steps']+2*config['training_steps'],
            discovery_steps=config['discovery_steps'], fresh_steps_per_condition=config['training_steps'],
            final_episodes=config['final_episodes'], coefficient=config['mean_raw_penalty'],
            original_archive_reproduced=all(reevaluated[m] == original['evaluation'][m] for m in reevaluated),
            frozen_rule_sha256=discovery['rule_sha256'], constant_reward=probe['mean_matched_constant'],
            scores=scores, paired_learned_minus_constant=paired, discovery=discovery_scores,
            reward_probe={k:probe['stats'][k] for k in ('warm_learning', 'warm_logit', 'warm_tanh_slope',
                'game_point_input_output_abs_delta', 'action_input_output_range', 'constant_mean_policy_target_tv',
                'constant_mean_policy_target_argmax_changed')})
        final = destination / 'verified'
        if final.exists():
            assert all(sha256(final / name) == digest for name, digest in entries.items())
        else:
            root.rename(final)
        (destination / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(passed=True, scores=scores, archived_files=len(entries))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('sha256')
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    verify(args.archive, args.sha256, args.destination)
