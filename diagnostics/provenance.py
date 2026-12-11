"""Save execution provenance without environment variables or credentials."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from diagnostics.common import save
root=Path('results/diagnostics')
files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('diagnostics').glob('*')) if p.is_file()}
save(root/'source_manifest.json',dict(source_sha256=files,python=platform.python_version(),platform=platform.platform(),
    data_sha256=hashlib.sha256(Path('data/two_box/levels.npz').read_bytes()).hexdigest(),
    pod_id='c2j3zidv2gkumq',volume_id='cyu4un9e0w',remote_root='/workspace/disco-diagnostics',
    baseline_preserved='/workspace/disco-sokoban/results/two_box_gpu',
    reproduction='bash diagnostics/reproduce_all.sh',
    note='Primary matrix ran original suite; separate follow-up script ran ablations, gated extensions and probes. Source changes during the matrix only added a 50k evaluation checkpoint for extensions; primary 50k behavior is unchanged.'))
(root/'runtime-freeze.txt').write_text(subprocess.check_output(['venv/bin/python','-m','pip','freeze'],text=True))
