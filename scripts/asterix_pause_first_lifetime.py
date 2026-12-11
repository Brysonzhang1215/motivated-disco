"""Finish lifetime one on Runpod and publish a resumable 200M checkpoint."""
import datetime
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import signal
import sys
import tarfile
import time
from pathlib import Path


ROOT = Path('/opt/disco-asterix')
RUN = Path('/opt/asterix-intrinsic-200m')
DURABLE = Path('/checkpoints/asterix-intrinsic-20261121-200m')
PAUSE = RUN / 'pause_after_lifetime_1'
VAULT = DURABLE / 'pause_after_lifetime_1'
SOURCE = RUN / 'source_verified.tgz'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def copy_checked(source, dest, *, local=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    target = dest.with_name(dest.name + '.copying') if local else dest
    shutil.copyfile(source, target)
    assert sha(target) == sha(source), dest
    if local:
        target.replace(dest)


def stage(name, **details):
    record = dict(stage=name, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **details)
    write(PAUSE / 'control_status.json', record)
    print('PAUSE_CONTROL', json.dumps(record), flush=True)


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().split()[2] not in ('Z', 'X')
    except FileNotFoundError:
        return False


def capture():
    """Hand off only the named discoverer, immediately after a durable save."""
    receipt = PAUSE / 'handoff.json'
    if receipt.exists():
        prior = read(receipt)
        assert not any(alive(pid) for pid in prior['old_pids'])
        assert sha(PAUSE / 'parent/checkpoint.pkl') == prior['sha256']
        return prior
    supervisor = int((RUN / 'supervisor.pid').read_text())
    supervisor_cmd = Path(f'/proc/{supervisor}/cmdline').read_bytes().split(b'\0')
    assert os.fsencode(ROOT / 'scripts/asterix_intrinsic_supervisor.py') in supervisor_cmd
    assert os.fsencode(RUN) in supervisor_cmd
    children = Path(f'/proc/{supervisor}/task/{supervisor}/children').read_text().split()
    assert len(children) == 1, children
    learner = int(children[0])
    child_cmd = Path(f'/proc/{learner}/cmdline').read_bytes().split(b'\0')
    assert b'disco_experiments.asterix_intrinsic_discover' in child_cmd
    assert os.fsencode(RUN / 'discovery') in child_cmd
    latest_path = DURABLE / 'discovery/checkpoint_latest.json'
    previous = read(latest_path)
    stage('waiting_for_next_checkpoint', previous_steps=previous['physical_steps'])
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        assert alive(supervisor) and alive(learner), 'Original discovery exited before handoff'
        try:
            latest = read(latest_path)
        except json.JSONDecodeError:
            time.sleep(.15)
            continue
        if latest['physical_steps'] > previous['physical_steps']:
            break
        time.sleep(.15)
    else:
        raise TimeoutError('No new durable checkpoint')
    assert latest['physical_steps'] < 100_000_000
    pids = [supervisor, learner]
    for pid in pids:
        os.kill(pid, signal.SIGSTOP)
    try:
        parent = PAUSE / 'parent'
        for name in ('checkpoint.pkl', 'manifest.json', 'config.json'):
            copy_checked(RUN / 'discovery' / name, parent / name, local=True)
        assert sha(parent / 'checkpoint.pkl') == latest['sha256'] == sha(latest_path.parent / latest['file'])
    except BaseException:
        for pid in reversed(pids):
            if alive(pid):
                os.kill(pid, signal.SIGCONT)
        raise
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
        if alive(pid):
            os.kill(pid, signal.SIGCONT)
    for _ in range(100):
        if not any(alive(pid) for pid in pids):
            break
        time.sleep(.1)
    assert not any(alive(pid) for pid in pids)
    latest.update(old_pids=pids, copied_full_state=True, automatic_final_training_disarmed=True)
    write(receipt, latest)
    copy_checked(receipt, VAULT / receipt.name)
    write(RUN / 'supervisor_status.json', dict(stage='finishing_first_lifetime', control_pid=os.getpid()))
    return latest


def finish():
    config = read(ROOT / 'configs/intrinsic_asterix_200m.json')
    assert config['lifetimes'] == 2 and config['lifetime_steps'] == 100_000_000
    assert config['discovery_steps'] == 200_000_000
    source_sha = read(RUN / 'launch.json')['source_archive_sha256']
    assert sha(SOURCE) == source_sha
    one_config = dict(config, lifetimes=1, discovery_steps=config['lifetime_steps'],
                      checkpoint_selection='first_lifetime_checkpoint')
    handoff = capture()
    # All accelerator imports happen after the previous GPU process exits.
    from disco_experiments.asterix_intrinsic_discover import discover
    from disco_experiments.asterix_intrinsic_rebudget import rebudget
    from disco_experiments.asterix_intrinsic_verify import verify_discovery
    from disco_experiments.asterix_intrinsic import tree_digest
    from disco_experiments.asterix_verify import equal_trees
    from disco_experiments.doorkey_train import mirror_checkpoint

    one = PAUSE / 'first_lifetime'
    if not (one / 'checkpoint.pkl').exists():
        proof = rebudget(one_config, one, PAUSE / 'parent', SOURCE, source_sha)
        assert proof['full_numerical_state_and_rng_preserved']
        assert proof['retained_physical_steps'] == handoff['physical_steps']
    if not (one / 'result.json').exists():
        stage('finishing_first_lifetime', target=one_config['discovery_steps'],
              retained_physical_steps=handoff['physical_steps'], final_training_steps=0)
        with (one / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            discover(one_config, one, VAULT / 'first_lifetime')
    stage('verifying_boundary')
    verify_discovery(one_config, one)
    result = read(one / 'result.json')
    assert result['physical_steps'] == 100_000_000 and result['lifetimes'] == 1
    assert not (RUN / 'training').exists() and not (one / 'lifetime_1.pkl').exists()
    resume = PAUSE / 'resume'
    if not (resume / 'resume_provenance.json').exists():
        rebudget(config, resume, one, SOURCE, source_sha)
    provenance = read(resume / 'resume_provenance.json')
    assert provenance['full_numerical_state_and_rng_preserved']
    assert provenance['checkpoint_sha256'] == sha(resume / 'checkpoint.pkl')
    with (resume / 'checkpoint.pkl').open('rb') as file:
        boundary = pickle.load(file)
    with (one / 'lifetime_0.pkl').open('rb') as file:
        lifetime = pickle.load(file)
    assert boundary['manifest']['config'] == config and boundary['life'] is None
    assert boundary['completed_lifetimes'] == [lifetime['summary']] == result['completed_lifetimes']
    assert lifetime['summary']['index'] == 0 and lifetime['life']['env'].steps == 100_000_000
    equal_trees(boundary['models'], lifetime['models'])
    assert tree_digest(lifetime['life']['state'].learner.params) == lifetime['summary']['final_agent_digest']
    assert tree_digest(boundary['models'].reward.params) == result['reward_digest']
    assert tree_digest(boundary['models'].lifetime.params) == result['lifetime_digest']
    development = boundary['history'][-1]
    assert development['physical_steps'] == 100_000_000
    # Restore the normal 200M discovery entry point to the exact boundary.
    original = RUN / 'discovery'
    for name in ('checkpoint.pkl', 'lifetime_0.pkl'):
        copy_checked(resume / name, original / name, local=True)
    copy_checked(one / 'progress.json', original / 'progress.json', local=True)
    assert read(original / 'manifest.json') == boundary['manifest']
    score = development['evaluation']
    paused = dict(phase='paused_after_first_lifetime', physical_steps=100_000_000,
                  target=config['discovery_steps'], completed_lifetimes=1, next_lifetime_index=1,
                  final_agent_training_steps=0, rule_outer_updates=0, frozen_rule_verified=True,
                  release_rule_sha256=result['rule_sha256'], reward_digest=result['reward_digest'],
                  value_digest=result['lifetime_digest'], optimizer_states_verified=True,
                  meta_updates=result['meta_updates'], agent_updates=result['agent_updates'],
                  evaluation_episodes=score['episodes'], development_mean=score['mean_return'],
                  development_median=score['median_return'], resume_checkpoint_sha256=sha(original / 'checkpoint.pkl'),
                  lifetime_snapshot_sha256=sha(original / 'lifetime_0.pkl'), seconds=result['seconds'])
    write(original / 'status.json', paused)
    mirror_checkpoint(original, DURABLE / 'discovery', 100_000_000)
    for name in ('checkpoint.pkl', 'lifetime_0.pkl', 'status.json', 'agent_settings.json'):
        copy_checked(original / name, DURABLE / 'discovery' / name)
    assert read(DURABLE / 'discovery/checkpoint_latest.json')['sha256'] == paused['resume_checkpoint_sha256']
    write(PAUSE / 'verification.json', dict(passed=True, **paused))
    write(RUN / 'supervisor_status.json', dict(stage='paused_after_first_lifetime', physical_steps=100_000_000))
    stage('packaging_verified_checkpoint', physical_steps=100_000_000)
    files = {'source_verified.tgz': SOURCE, 'requirements.freeze.txt': RUN / 'requirements.freeze.txt',
             'launch.json': RUN / 'launch.json', 'handoff.json': PAUSE / 'handoff.json',
             'verification.json': PAUSE / 'verification.json', 'control.py': Path(__file__),
             'discovery/boundary_provenance.json': resume / 'resume_provenance.json',
             'first_lifetime/handoff_provenance.json': one / 'resume_provenance.json'}
    for name in ('checkpoint.pkl', 'lifetime_0.pkl', 'manifest.json', 'config.json',
                 'agent_settings.json', 'progress.json', 'status.json'):
        files['discovery/' + name] = original / name
    for name in ('discovery.pkl', 'result.json', 'verification.json', 'config.json', 'manifest.json', 'checkpoint.pkl'):
        files['first_lifetime/' + name] = one / name
    for name in ('preflight/intrinsic_preflight.json', 'preflight/extension_verification.json',
                 'discovery/resume_verification.json', 'budget_change_capture.json', 'discovery.log'):
        files['prior/' + name] = RUN / name
    # All learner output is flushed before its last log snapshot is taken.
    sys.stdout.flush()
    if (PAUSE / 'worker.log').exists():
        copy_checked(PAUSE / 'worker.log', PAUSE / 'first_lifetime.log', local=True)
        files['first_lifetime.log'] = PAUSE / 'first_lifetime.log'
    checks = {name: dict(bytes=path.stat().st_size, sha256=sha(path)) for name, path in files.items()}
    write(PAUSE / 'SHA256SUMS.json', checks)
    files['SHA256SUMS.json'] = PAUSE / 'SHA256SUMS.json'
    archive = PAUSE / 'pause_after_lifetime_1.tgz'
    temporary = archive.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=3) as tar:
        for name, path in sorted(files.items()):
            tar.add(path, arcname='pause_after_lifetime_1/' + name, recursive=False)
    temporary.replace(archive)
    copy_checked(archive, VAULT / archive.name)
    receipt = dict(archive=archive.name, bytes=archive.stat().st_size, sha256=sha(archive),
                   durable_copy_verified=True, steps=100_000_000, final_agent_training_steps=0,
                   files_verified=len(checks))
    write(PAUSE / 'archive_receipt.json', receipt)
    copy_checked(PAUSE / 'archive_receipt.json', VAULT / 'archive_receipt.json')
    stage('ready_for_download', **receipt)


if __name__ == '__main__':
    PAUSE.mkdir(parents=True, exist_ok=True)
    VAULT.mkdir(parents=True, exist_ok=True)
    with (PAUSE / 'control.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (PAUSE / 'archive_receipt.json').exists():
            try:
                finish()
            except BaseException as error:
                stage('control_failed', error=repr(error))
                raise
