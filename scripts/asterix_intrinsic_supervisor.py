"""Detached Runpod supervisor: verified discovery -> fresh training -> comparison."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/opt/disco-asterix'))
    parser.add_argument('--output', type=Path, default=Path('/opt/asterix-intrinsic-400m'))
    parser.add_argument('--durable', type=Path, required=True)
    parser.add_argument('--python', default='/opt/asterix-venv/bin/python')
    parser.add_argument('--source', type=Path, default=Path('/opt/asterix-intrinsic-source.tgz'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--artifact-name')
    parser.add_argument('--discovery-timeout', type=int, default=604800)
    args = parser.parse_args()
    root, output, durable = args.root, args.output, args.durable
    output.mkdir(parents=True, exist_ok=True); durable.mkdir(parents=True, exist_ok=True)
    config = args.config or root/'configs/intrinsic_asterix_400m.json'
    config_data = json.loads(config.read_text())
    artifact_name = args.artifact_name or f"intrinsic_asterix_{config_data['discovery_steps'] // 1000000}m"
    assert '/' not in artifact_name and artifact_name not in ('.', '..')
    baseline = root/'results/disco103_asterix_100m'
    env = os.environ.copy()
    env.update(PYTHONPATH=str(root)+':'+str(root/'vendor/disco_rl'), JAX_PLATFORMS='cuda,cpu',
        XLA_PYTHON_CLIENT_PREALLOCATE='true', XLA_PYTHON_CLIENT_MEM_FRACTION='0.8',
        XLA_FLAGS='--xla_gpu_enable_command_buffer=', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
        LD_LIBRARY_PATH='/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/lib64')
    rc = 1
    try:
        shutil.copyfile(args.source, output/'source_verified.tgz')
        shutil.copyfile(args.source, durable/'source_verified.tgz')
        with (output/'requirements.freeze.txt').open('w') as f:
            subprocess.run([args.python, '-m', 'pip', 'freeze'], stdout=f, check=True)
        proof = json.loads((output/'preflight/intrinsic_preflight.json').read_text())
        assert proof['passed'] and proof['config'] == json.loads(config.read_text())
        for name, sha in proof['source_hashes'].items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest() == sha, name
        phases = [
            ('discovery', ['-m', 'disco_experiments.asterix_intrinsic_discover', '--config', str(config),
                '--output', str(output/'discovery'), '--durable', str(durable/'discovery')], args.discovery_timeout),
            ('discovery_verification', ['-m', 'disco_experiments.asterix_intrinsic_verify', '--config', str(config),
                '--output', str(output/'discovery'), '--discovery', str(output/'discovery'), '--baseline', str(baseline), '--discovery-only'], 1800),
            ('training', ['-m', 'disco_experiments.asterix_intrinsic_train', '--config', str(config),
                '--output', str(output/'training'), '--durable', str(durable/'training'),
                '--discovery', str(output/'discovery'), '--baseline', str(baseline)], 86400),
            ('verification', ['-m', 'disco_experiments.asterix_intrinsic_verify', '--config', str(config),
                '--output', str(output/'training'), '--discovery', str(output/'discovery'), '--baseline', str(baseline)], 3600),
        ]
        for name, command, timeout in phases:
            status = dict(stage=name, started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
            (output/'supervisor_status.json').write_text(json.dumps(status)+'\n')
            print(json.dumps(status), flush=True)
            with (output/(name+'.log')).open('a') as f:
                subprocess.run([args.python]+command, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT,
                               check=True, timeout=timeout)
        assert json.loads((output/'training/verification.json').read_text())['passed']
        rc = 0
    except Exception:
        traceback.print_exc()
    finally:
        (output/'exit_code').write_text(str(rc)+'\n')
        shutil.copyfile(__file__, output/'run_supervisor.py')
        checks = {}
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.name not in ('.lock', 'SHA256SUMS.json', 'archive_receipt.json'):
                relative = path.relative_to(output).as_posix()
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                checks[relative] = dict(sha256=sha, bytes=path.stat().st_size)
                target = durable/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                assert hashlib.sha256(target.read_bytes()).hexdigest() == sha
        (output/'SHA256SUMS.json').write_text(json.dumps(checks, indent=2)+'\n')
        shutil.copyfile(output/'SHA256SUMS.json', durable/'SHA256SUMS.json')
        archive = output.with_suffix('.tgz')
        with tarfile.open(archive, 'w:gz') as tar:
            for path in sorted(output.rglob('*')):
                if path.is_file() and path.name not in ('.lock', 'archive_receipt.json'):
                    tar.add(path, arcname=artifact_name+'/'+path.relative_to(output).as_posix())
        receipt = dict(exit_code=rc, archive=str(archive), bytes=archive.stat().st_size,
            sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), durable_copies_verified=True,
            finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (output/'archive_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__': main()
