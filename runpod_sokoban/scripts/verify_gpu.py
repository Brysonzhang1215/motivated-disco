"""Verify upstream provenance, two-box solvability and unchanged GPU updates."""
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import jax
import numpy as np
from disco_rl import agent as official
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.two_box_data import prepare
from disco_experiments.sokoban_env import make_env
from disco_experiments.sokoban_train import build_agent
from disco_experiments.release_train import collect_fn
from disco_experiments.compact_replay import CompactReplay

assert jax.default_backend() == 'gpu', jax.devices()
root = Path.cwd()
upstream = root / 'vendor/disco_rl'
commit = subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
assert commit == '9059a29f7121d60948f25ef165e08e050e9399c8'
installed = Path(importlib.import_module('disco_rl').__file__).parent
files = 0
for p in sorted((upstream/'disco_rl').rglob('*.py')):
    rel = p.relative_to(upstream)
    blob = subprocess.check_output(['git','-C',str(upstream),'show',f'{commit}:{rel}'])
    assert blob == p.read_bytes() == (installed/p.relative_to(upstream/'disco_rl')).read_bytes(), rel
    files += 1
assert weight_sha256() == 'dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
config = json.loads((root/'configs/two_box_gpu.json').read_text())
data, manifest = prepare()
env = make_env(data['train'],2,num_boxes=2,frame_stack=4,terminal_observation_reset=True)
agent = build_agent(env, config)
assert agent.settings.to_dict() == official.get_settings_disco().to_dict()
learner = jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
actor = agent.initial_actor_state(jax.random.PRNGKey(1))
es, ts = env.reset(jax.random.PRNGKey(2))
_, _, _, rollout, _, _ = collect_fn(env,agent,28)(learner.params,actor,es,ts,jax.random.PRNGKey(3))
replay = CompactReplay(2,17)
replay.add(rollout)
packed = replay.sample(2)
indices = np.random.default_rng(17).integers(2,size=2)
raw = jax.tree.map(lambda x:x[:,indices],rollout)
eta = load_disco103()
@jax.jit
def update(state,batch,key):
    return agent.learner_step(rng=key,rollout=batch,learner_state=state,agent_net_state={},update_rule_params=eta,is_meta_training=False)
a, b = learner, learner
errors = []
for i in range(3):
    a, _, logs = update(a, raw, jax.random.PRNGKey(10+i))
    b, _, _ = update(b, packed, jax.random.PRNGKey(10+i))
    maximum = 0.
    for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
        np.testing.assert_allclose(x,y,rtol=3e-5,atol=3e-6)
        assert np.isfinite(np.asarray(x)).all()
        maximum = max(maximum,float(np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0)))
    errors.append(maximum)
    print('GPU_NATIVE_UPDATE_VERIFIED',i+1,float(logs['total_loss']),flush=True)
result = dict(backend=jax.default_backend(),devices=[str(d) for d in jax.devices()],jax=jax.__version__,upstream_commit=commit,upstream_python_files_verified=files,official_agent_settings_unchanged=True,rule_sha256=weight_sha256(),compact_raw_update_max_absolute_errors=errors,dataset_sha256=manifest['dataset_sha256'])
(root/'results/gpu_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
