"""Read-back verification of completed experiments and saved policy artifacts."""
import hashlib
import json
from pathlib import Path
import subprocess
from diagnostics.common import save
root=Path('results/diagnostics');paths=sorted(root.rglob('result.json'));assert len(paths)==57,len(paths)
models={};updates=steps=0
for p in paths:
    r=json.loads(p.read_text());assert r['completed'] and r['parameter_change_norm']>0
    for h in r['history']:
        if h['metrics']:assert h['metrics']['finite']==1
    assert r['history'][-1]['steps']>=r['config']['steps']
    updates+=r['history'][-1]['updates'];steps+=r['history'][-1]['steps']
    model=p.parent/'policy.pkl';assert model.is_file()
    with model.open('rb') as f:models[str(model)]=hashlib.file_digest(f,'sha256').hexdigest()
upstream=Path('/workspace/disco-sokoban/vendor/disco_rl');count=0
for p in (upstream/'disco_rl').rglob('*.py'):
    assert p.read_bytes()==subprocess.check_output(['git','-C',str(upstream),'show','HEAD:'+str(p.relative_to(upstream))]);count+=1
w=upstream/'disco_rl/update_rules/weights/disco_103.npz'
assert hashlib.sha256(w.read_bytes()).hexdigest()=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
probes=json.loads((root/'counterfactual_probes.json').read_text());assert len(probes)==4
assert all(p['transitions']==28 and p['batch']==64 for p in probes)
assert all(v['finite']==1 for p in probes for v in p['reward_multiplier'].values())
save(root/'final_verification.json',dict(completed_runs=len(paths),total_executed_physical_steps=steps,total_optimizer_steps=updates,
    all_parameters_changed=True,all_checked_training_states_finite=True,original_source_files_unchanged=count,
    frozen_weights_unchanged=True,matched_shape_counterfactual_probes=4,policy_sha256=models))
print('FINAL_VERIFIED',len(paths),steps,updates,count,flush=True)
