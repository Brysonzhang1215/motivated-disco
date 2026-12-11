"""Run a finite GPU training job and record status on durable storage."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ['JAX_PLATFORMS']='cuda'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
os.environ['PYTHONPATH']=str(ROOT)
OUT=ROOT/'results/two_box_gpu'
OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'writer.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert Path('/workspace').is_mount(), 'Checkpoint network volume is missing'
verification=json.loads((ROOT/'results/gpu_verification.json').read_text())
assert verification['official_agent_settings_unchanged'] and verification['backend']=='gpu'
config=json.loads((ROOT/'configs/two_box_gpu.json').read_text())
started=time.time()
def status(value):
    value.update(pod_id=os.environ.get('RUNPOD_POD_ID'),updated_unix=time.time())
    path=OUT/'job_status.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
status(dict(state='training',target_steps=config['physical_steps']))
with (OUT/'train.log').open('a') as log:
    child=subprocess.Popen([sys.executable,'-u','-m','disco_experiments.sokoban_train','--config','configs/two_box_gpu.json','--output',str(OUT)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    print('TRAINER_PID',child.pid,flush=True)
    try:
        code=child.wait(timeout=config['wall_limit_seconds']+900)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        status(dict(state='hard_timeout',elapsed_seconds=time.time()-started))
        raise SystemExit(124)
if code:
    status(dict(state='failed',exit_code=code,elapsed_seconds=time.time()-started));raise SystemExit(code)
result=json.loads((OUT/'result.json').read_text())
if result['completed']:
    subprocess.run([sys.executable,'-m','disco_experiments.sokoban_report',str(OUT)],check=True)
checkpoint=OUT/'checkpoint.pkl'
with checkpoint.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
status(dict(state='completed' if result['completed'] else 'wall_limit_reached',physical_steps=result['physical_steps'],updates=result['updates'],checkpoint_sha256=digest,elapsed_seconds=time.time()-started,checkpoint_on_network_volume=True))
print('TRAINING_FINISHED',result['physical_steps'],digest,flush=True)
