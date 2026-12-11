"""Read-only source/runtime verification for the actual-Atari diagnostic."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import disco_rl
from disco_experiments.agents import weight_sha256


def run(out='results/atari'):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    repo=Path('/workspace/disco-sokoban/vendor/disco_rl')
    commit='9059a29f7121d60948f25ef165e08e050e9399c8'
    installed=Path(disco_rl.__file__).parent
    files=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',commit],text=True).splitlines()
    verified=[]
    for name in files:
        if not name.startswith('disco_rl/') or not name.endswith('.py'):continue
        expected=subprocess.check_output(['git','-C',str(repo),'show',commit+':'+name])
        assert (repo/name).read_bytes()==expected
        assert (installed/Path(name).relative_to('disco_rl')).read_bytes()==expected
        verified.append(name)
    weights=weight_sha256()
    assert weights=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    result=dict(python=platform.python_version(),official_commit=commit,
        official_source_files_identical=len(verified),weights_sha256=weights,
        runtime_versions={name:importlib.metadata.version(name) for name in ('jax','jaxlib','rlax','dm-haiku','gymnasium','ale-py','numpy')},
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('diagnostics').glob('*atari*.py')},
        pod_id='ogour748t49d7u',volume_id='cyu4un9e0w',
        emulator_smoke=(root/'ale_smoke.txt').read_text(),adapter_tests=(root/'tests.txt').read_text(),
        protocol='Actual ALE SpaceInvaders-v5,128 RAMbytes/255,stack4,frameskip4,sticky.25,6minimalactions,native unclipped rewards,full-game terminals',
        algorithm='Released architecture/heads,42 frozen Disco103 tensors,original loss/optimizer,learning_rate3e-4,uniform trajectory replay')
    (root/'runtime.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','adapter_tests')},indent=2))


if __name__=='__main__':run()
