"""Finite user-approved two-box Disco stage; no claim of four-box success."""
import argparse
import fcntl
import json
from pathlib import Path
import time
from disco_experiments.sokoban_train import run
from disco_experiments.sokoban_report import report
from disco_experiments.baseline_pipeline import passes
from disco_experiments.runner import save_json


def stage(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    status=dict(status='smoke_test',task='Two-box reverse-generated Sokoban curriculum',
        num_boxes=2,four_box_goal_status='Not established; previous5M result is zero solves',
        runtime=str(Path.cwd()),runs=[])
    status_path=output/'stage.json';save_json(status_path,status)
    smoke=json.loads(Path('configs/two_box_smoke.json').read_text())
    run(smoke,output/'smoke')
    checked=json.loads((output/'smoke/result.json').read_text())
    expected_count=440041 if smoke.get('encoder')=='scaled_impala' else 1730961
    assert checked['completed'] and checked['parameter_count']==expected_count
    base=json.loads(Path('configs/two_box_seed0.json').read_text())
    for seed in [0,1,2]:
        config=dict(base,seed=seed)
        Path(f'configs/two_box_seed{seed}.json').write_text(json.dumps(config,indent=2)+'\n')
        status.update(status='training',active_seed=seed,active_output=str(output/f'seed{seed}'))
        save_json(status_path,status)
        run(config,output/f'seed{seed}')
        result=json.loads((output/f'seed{seed}/result.json').read_text())
        if not result['completed']:
            status.update(status='needs_analysis',reason='Declared interaction budget not reached within wall limit')
            save_json(status_path,status);return
        report(output/f'seed{seed}')
        good=passes(result,minimum_solve=.15)
        status['runs'].append(dict(seed=seed,directory=str(output/f'seed{seed}'),
            physical_steps=result['physical_steps'],wall_seconds=result['wall_seconds'],
            final=result['history'][-1]['validation'],baseline=result['baseline'],score_gate_pass=good))
        save_json(status_path,status)
        if seed==0 and not good:
            status.update(status='needs_analysis',reason='Two-box development seed did not improve sufficiently over controls')
            save_json(status_path,status);return
    status.update(status='two_box_replicated_pending_audit' if all(r['score_gate_pass'] for r in status['runs']) else 'needs_analysis',
        reason='Review all three seeds and demonstration; two-box results do not establish four-box performance')
    save_json(status_path,status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    lock_path=Path(args.output).resolve();lock_path.mkdir(parents=True,exist_ok=True)
    with (lock_path/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage(args.output)
