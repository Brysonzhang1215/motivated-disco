"""Finite, sequential Disco baseline experiments; never declares research success.

Wait for the existing 5M process. If its final validation score fails the
development gate, run the pre-verified protocol calibration. Freeze a working
configuration before seeds1/2; otherwise stop for analysis. No task changes,
unbounded sweeps, external services, or parallel sustained training jobs.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import signal
import sys
import time


ROOT=Path(__file__).resolve().parents[1]
RULE_SHA='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'


def read(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def passes(result,minimum_solve=.05):
    if not result.get('completed') or not result.get('history'): return False
    score=result['history'][-1]['validation']['sampled']
    controls=list(result['baseline'].values())
    if not all(math.isfinite(score[k]) for k in ['solve_rate','mean_return']): return False
    return (score['solve_rate']>=minimum_solve and score['solve_rate']>0
            and all(score['solve_rate']>b['solve_rate'] and score['mean_return']>b['mean_return'] for b in controls))


def existing_process(pid):
    process=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    if process.returncode: return False
    command=process.stdout.strip()
    # Treat an unrelated reused PID as stopped, never as our training process.
    return 'disco_experiments.sokoban_train' in command and 'results/sokoban_5m' in command


def verified_result(directory,config):
    manifest=read(directory/'manifest.json')
    if manifest['config']!=config: raise ValueError('Experiment config mismatch')
    if manifest['hardware']['disco103_sha256']!=RULE_SHA: raise ValueError('Disco103 weights changed')
    result=read(directory/'result.json')
    if not result['completed'] or result['physical_steps']<config['physical_steps']:
        raise ValueError('Run did not finish its declared budget; analyse before continuing')
    return result


def run(existing_pid,python):
    os.chdir(ROOT)
    state_path=ROOT/'results/baseline_pipeline.json'
    state=dict(status='waiting_for_original_5m',controller_pid=os.getpid(),
        existing_training_pid=existing_pid,python=python,runs=[],
        development_gate='Final sampled validation solves >=5%, with return and solve rate above both controls',
        replication_gate='Nonzero held-out solves and improvement over both controls in every seed',
        final_test='Reserved and unscored during calibration')
    save(state_path,state)
    print('Waiting for the live original-protocol 5M process',flush=True)
    while existing_process(existing_pid): time.sleep(20)
    original_config=read(ROOT/'configs/sokoban_5m.json')
    original_output=ROOT/'results/sokoban_5m'
    original=verified_result(original_output,original_config)
    state['runs'].append(dict(directory=str(original_output),config=original_config,development_pass=passes(original)))

    def train(config_path,output):
        config=read(config_path)
        if (output/'result.json').exists() and read(output/'result.json').get('completed'):
            return verified_result(output,config)
        log_path=output.with_suffix('.log')
        command=[python,'-u','-m','disco_experiments.sokoban_train',
            '--config',str(config_path),'--output',str(output)]
        with log_path.open('a') as logfile:
            process=subprocess.Popen(command,stdout=logfile,stderr=subprocess.STDOUT,cwd=ROOT)
            state.update(status='training',active_directory=str(output),active_training_pid=process.pid,
                active_config=config,active_log=str(log_path))
            save(state_path,state)
            print(f'Training {output.name}, seed{config["seed"]}, PID{process.pid}',flush=True)
            try:
                code=process.wait(timeout=config['wall_limit_seconds']+300)
            except subprocess.TimeoutExpired:
                # Bound a stuck startup/I/O process as well as the learner's
                # own timer. Its atomic periodic checkpoints remain resumable.
                process.send_signal(signal.SIGINT)
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate();process.wait(timeout=30)
                raise RuntimeError('Training exceeded its wall limit plus five-minute startup allowance')
        state.update(status='checking_result',active_training_pid=None)
        save(state_path,state)
        if code: raise RuntimeError(f'Training exited with code {code}; inspect {log_path}')
        return verified_result(output,config)

    def report(output):
        with (ROOT/'results/baseline_pipeline_reports.log').open('a') as logfile:
            try:
                completed=subprocess.run([python,'-m','disco_experiments.sokoban_report',str(output)],
                    stdout=logfile,stderr=subprocess.STDOUT,timeout=60,cwd=ROOT)
                if completed.returncode: raise RuntimeError(f'Report exited {completed.returncode}')
            except (subprocess.TimeoutExpired,RuntimeError) as error:
                state.setdefault('report_warnings',[]).append(dict(directory=str(output),error=repr(error)))
                save(state_path,state)

    report(original_output)
    if passes(original):
        selected_config=original_config;selected_output=original_output
    else:
        readiness=read(ROOT/'results/sokoban_calibration_readiness.json')
        config_path=ROOT/readiness['config']
        if not readiness['ready_for_training'] or hashlib.sha256(config_path.read_bytes()).hexdigest()!=readiness['config_sha256']:
            raise ValueError('Calibration no longer matches the verified configuration')
        selected_config=read(config_path);selected_output=ROOT/'results/sokoban_calibrated'
        calibrated=train(config_path,selected_output)
        report(selected_output)
        state['runs'].append(dict(directory=str(selected_output),config=selected_config,development_pass=passes(calibrated)))
        if not passes(calibrated):
            state.update(status='needs_analysis',reason='Protocol calibration failed the development gate')
            save(state_path,state);print(state['reason'],flush=True)
            return

    # Freeze before replication. No retuning or test-set scoring here.
    state.update(status='replicating',frozen_config=selected_config,frozen_seed0_directory=str(selected_output))
    save(state_path,state)
    for seed in [1,2]:
        config=dict(selected_config,seed=seed)
        config_path=ROOT/f'configs/baseline_frozen_seed{seed}.json'
        if config_path.exists() and read(config_path)!=config: raise ValueError('Frozen seed config conflict')
        save(config_path,config)
        output=ROOT/f'results/baseline_frozen_seed{seed}'
        result=train(config_path,output);report(output)
        good=passes(result,minimum_solve=0)
        state['runs'].append(dict(directory=str(output),config=config,replication_pass=good))
        save(state_path,state)
        if not good:
            state.update(status='needs_analysis',reason=f'Frozen baseline did not replicate on seed{seed}')
            save(state_path,state);print(state['reason'],flush=True)
            return
    state.update(status='replicated_pending_audit',active_training_pid=None,
        reason='Three seeds passed the score gate; independently audit fidelity and results before claiming success')
    save(state_path,state);print(state['reason'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-pid',type=int,required=True)
    parser.add_argument('--python',default=sys.executable)
    args=parser.parse_args()
    # One controller per workspace, including concurrent goal continuations.
    with (ROOT/'results/baseline_pipeline.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('A baseline pipeline is already live')
        try: run(args.existing_pid,args.python)
        except Exception as error:
            save(ROOT/'results/baseline_pipeline_error.json',dict(error=repr(error),controller_pid=os.getpid()))
            raise


if __name__=='__main__': main()
