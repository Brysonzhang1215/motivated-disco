"""Read-only source and frozen-checkpoint provenance for the Q audit."""
import argparse
import hashlib
import inspect
import json
import platform
import subprocess
from pathlib import Path

import jax
import numpy as np
import rlax
import disco_rl
from disco_experiments.agents import weight_sha256
from diagnostics.q_trajectories import cases

COMMIT = '9059a29f7121d60948f25ef165e08e050e9399c8'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def run(out='results/q_audit', final=False):
    out = Path(out);out.mkdir(parents=True, exist_ok=True)
    repo = Path('/workspace/disco-sokoban/vendor/disco_rl')
    files = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', COMMIT], text=True).splitlines()
    installed = Path(disco_rl.__file__).parent
    checked = []
    for name in files:
        if not name.startswith('disco_rl/') or not name.endswith('.py'):continue
        expected = subprocess.check_output(['git', '-C', str(repo), 'show', COMMIT+':'+name])
        source = repo/name;active = installed/Path(name).relative_to('disco_rl')
        assert source.read_bytes() == expected, name
        assert active.read_bytes() == expected, str(active)
        checked.append(name)
    checkpoint_hashes = {c['name']:digest(c['policy_path']) for c in cases() if c['policy_path']}
    info = dict(python=platform.python_version(), jax=jax.__version__, rlax=rlax.__version__,
        devices=list(map(str,jax.devices())), official_commit=COMMIT,
        installed_source=str(installed), official_python_files_identical=len(checked),
        checked_files=checked, pretrained_weights_sha256=weight_sha256(),
        checkpoint_sha256=checkpoint_hashes, optimizer_steps_taken=0,
        learning_rate=.0003, discount=.997, retrace_lambda=.95,
        architecture='Released Disco103 agent MLP/action-LSTM and output heads',
        rewards='Sparse +10 completion only; all other physical/reset transitions zero',
        replay='Existing uniform-replay checkpoints; no new learner updates or replay changes',
        pod_id='4ya3xl13hxlxxh', network_volume_id='cyu4un9e0w')
    before = out/'runtime_before.json'
    if final:
        original = json.loads(before.read_text())
        assert original['checkpoint_sha256'] == checkpoint_hashes
        assert original['pretrained_weights_sha256'] == info['pretrained_weights_sha256']
        info['all_checkpoint_files_unchanged'] = True
        info['weights_unchanged'] = True
        tests=(out/'tests.txt').read_text()
        assert '20 passed' in tests and 'failed' not in tests
        info['numerical_and_transition_tests'] = '20 passed; 3 dependency deprecation warnings'
        info['diagnostic_source_sha256']={str(p):digest(p) for p in sorted(Path('diagnostics').glob('q_*.py'))}
        (out/'runtime.json').write_text(json.dumps(info,indent=2)+'\n')
    else:
        before.write_text(json.dumps(info,indent=2)+'\n')
    functions = (rlax.signed_hyperbolic, rlax.signed_parabolic, rlax.general_off_policy_returns_from_q_and_v)
    (out/'rlax_reference_source.txt').write_text('\n\n'.join(inspect.getsource(f) for f in functions))
    print(json.dumps({k:v for k,v in info.items() if k not in ('checkpoint_sha256','checked_files')},indent=2),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/q_audit');p.add_argument('--final',action='store_true')
    a=p.parse_args();run(a.out,a.final)
