"""Record a verified Runpod stop and a compact experiment summary on the Mac."""
import argparse
import json
from pathlib import Path


def record(root, evidence, output):
    proof = json.loads((output / 'download_verification.json').read_text())
    assert proof['passed'] and proof['integrity_verified']
    meta = json.loads((output / 'runpod.json').read_text())
    config = json.loads((output / 'training/config.json').read_text())
    assert evidence['pod_id'] == meta['pod_id'] and evidence['status'] == 'EXITED'
    (output / 'pod_stopped.json').write_text(json.dumps(evidence, indent=2) + '\n')
    meta.update(status='completed', pod_status='EXITED', stopped_at=evidence['stopped_at'],
                download_verified=True, discovery_completed_steps=config['discovery_steps'],
                training_completed_steps=config['training_steps'])
    (output / 'runpod.json').write_text(json.dumps(meta, indent=2) + '\n')
    comparison = json.loads((output / 'training/comparison.json').read_text())
    scores = {policy: {mode: {key: comparison[policy][mode][key]
                              for key in ('episodes', 'mean_return', 'median_return')}
                        for mode in ('sampled', 'greedy')}
              for policy in ('original', 'intrinsic')}
    path = root / 'CURRENT_BASELINE.md'
    previous = path.read_text()
    boundary = previous.index('Previous completed task (21 November 2026):')
    relative = output.relative_to(root).as_posix()
    discovery_m, lifetime_m, training_m = (config[k] / 1e6 for k in
        ('discovery_steps', 'lifetime_steps', 'training_steps'))
    summary = (
        f"Completed intrinsic Asterix experiment: **{discovery_m:g}M discovery actions across {config['lifetimes']} fresh "
        f'{lifetime_m:g}M lifetimes, followed by {training_m:g}M training actions for a fresh seed-0 agent with the '
        'discovered reward frozen**. The published Disco103 architecture and weights stayed '
        'frozen. Only the reward and lifetime-value networks trained in the outer loop.\n\n'
        'On the same 256 reserved evaluation episodes, sampled mean score was '
        f"{scores['intrinsic']['sampled']['mean_return']:.4f} intrinsic versus "
        f"{scores['original']['sampled']['mean_return']:.4f} original; greedy mean was "
        f"{scores['intrinsic']['greedy']['mean_return']:.4f} versus "
        f"{scores['original']['greedy']['mean_return']:.4f}. This is one final training seed "
        f'with {discovery_m:g}M additional discovery actions. All final checks and downloaded artifact hashes '
        f"passed; worker `{meta['pod_id']}` is confirmed stopped (`EXITED`). Full discovery state is retained for adding lifetimes later. "
        f'[Report]({relative}/training/REPORT.md) · '
        f'[Comparison]({relative}/training/comparison.json) · '
        f'[Download verification]({relative}/download_verification.json).\n\n'
    )
    path.write_text(summary + previous[boundary:])
    return dict(completed=True, worker_stopped=True, discovery_steps=config['discovery_steps'],
                training_steps=config['training_steps'], scores=scores,
                original_reproduced=comparison['original_reproduced'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--evidence-json', required=True)
    args = parser.parse_args()
    print(json.dumps(record(args.root, json.loads(args.evidence_json),
                           args.output or args.root / 'results/intrinsic_asterix_400m')))
