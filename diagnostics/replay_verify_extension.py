"""Read back exact-state extensions and check their matched budgets/provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
from diagnostics.replay_verify import digest
root=Path('results/replay_staleness');paths=sorted((root/'extended').glob('*/result.json'))
assert len(paths)==6,len(paths)
records=[];model_hashes={};additional_steps=additional_updates=0
for p in paths:
    r=json.loads(p.read_text());c=r['config'];base=json.loads((root/p.parent.name/'result.json').read_text())
    assert r['completed'] and c['task']=='fixed_two' and c['fresh_trajectories'] in [0,8]
    assert c['learning_rate']==.0003 and c['collections_per_update']==4 and c['physical_steps']==200000
    old_final=base['history'][-1]
    copied=next(h for h in r['history'] if h['checkpoint']=='budget50000')
    assert copied['evaluation']==old_final['evaluation'] and copied['train']==old_final['train']
    assert copied['updates']==old_final['updates'] and copied['steps']==old_final['steps']
    assert 200000<=r['history'][-1]['steps']<200224
    u=json.loads((p.parent/'updates.json').read_text())
    assert len(u)==r['history'][-1]['updates'] and all(x['finite']==1 for x in u)
    assert all(x['actual_parameter_delta_norm']>0 and x['fresh_unique_count']==c['fresh_trajectories'] for x in u)
    if c['fresh_trajectories']:assert all(x['fresh_policy_age_max']==0 for x in u)
    assert all(np.isfinite(v) for x in u for v in x.values() if isinstance(v,(int,float)))
    assert max(x['fresh_logit_max_error'] for x in u)<.001 and max(abs(x['fresh_behaviour_kl']) for x in u)<1e-6
    assert all(any(h['updates']==k for h in r['history']) for k in [400,600,800])
    additional_steps+=r['history'][-1]['steps']-old_final['steps']
    additional_updates+=len(u)-old_final['updates']
    for filename in ['policy.pkl','checkpoint.pkl']:model_hashes[str(p.parent/filename)]=digest(p.parent/filename)
    records.append(dict(directory=str(p.parent),fresh=c['fresh_trajectories'],seed=c['seed'],steps=r['history'][-1]['steps'],updates=len(u),
        success=r['history'][-1]['evaluation']['success_rate'],source_50k_evaluation_retained_exactly=True,
        max_fresh_logit_error=max(x['fresh_logit_max_error'] for x in u)))
for n in [0,8]:
    updates=[r['updates'] for r in records if r['fresh']==n];assert len(updates)==3
base_verification=json.loads((root/'verification.json').read_text())
for p,h in base_verification['model_sha256'].items():assert digest(p)==h,'Original 50k evidence was modified'
result=dict(completed_extensions=6,additional_physical_steps=additional_steps,additional_optimizer_steps=additional_updates,
    total_study_physical_steps=base_verification['total_physical_steps']+additional_steps,
    total_study_optimizer_steps=base_verification['total_optimizer_steps']+additional_updates,
    original_50k_checkpoints_unchanged=True,all_fresh_entries_current_and_distinct=True,all_checked_updates_finite=True,
    rows=records,model_sha256=model_hashes)
(root/'extension_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print('EXTENSIONS_VERIFIED',len(paths),additional_steps,additional_updates,flush=True)
