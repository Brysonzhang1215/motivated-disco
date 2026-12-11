"""Verify measured replay freshness and preserve reproducible study evidence."""
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import numpy as np

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(root='results/replay_staleness'):
    root=Path(root);primary=sorted(root.glob('*/result.json'));supp=sorted((root/'original_cadence').glob('*/result.json'))
    assert len(primary)==18 and len(supp)==6,(len(primary),len(supp))
    records=[];models={};total_steps=total_updates=0
    for p in primary+supp:
        r=json.loads(p.read_text());c=r['config'];u=json.loads((p.parent/'updates.json').read_text())
        assert r['completed'] and r['parameter_change_norm']>0
        expected_cadence=1 if p in supp else 4
        for k,v in dict(learning_rate=.0003,actor_streams=2,collections_per_update=expected_cadence,
            transitions=28,replay_batch=64,replay_capacity=1024,reward='sparse',reset='explicit',frame_stack=4).items():assert c[k]==v,(p,k)
        h=r['history'][-1];assert 50000<=h['steps']<50000+56*expected_cadence
        assert len(u)==h['updates'] and h['updates']>200
        if p in primary:assert h['updates']==219
        n=c['fresh_trajectories'];assert n in (0,2,8)
        assert all(x['fresh_unique_count']==n for x in u)
        if n:assert all(x['fresh_policy_age_max']==0 for x in u)
        assert all(x['finite']==1 and x['actual_parameter_delta_norm']>0 for x in u)
        assert all(np.isfinite(v) for x in u for v in x.values() if isinstance(v,(int,float)))
        assert max(x['fresh_behaviour_kl'] for x in u)<1e-6
        assert max(x['fresh_logit_max_error'] for x in u)<1e-3
        for filename in ['policy.pkl','checkpoint.pkl']:
            path=p.parent/filename;assert path.is_file() and path.stat().st_size>0;models[str(path)]=digest(path)
        total_steps+=h['steps'];total_updates+=h['updates']
        records.append(dict(directory=str(p.parent),seed=c['seed'],task=c['task'],fresh=n,cadence=expected_cadence,
            steps=h['steps'],updates=h['updates'],verified_update_count=len(u),
            max_fresh_policy_age=0 if n else None,max_fresh_logit_error=max(x['fresh_logit_max_error'] for x in u),
            max_abs_fresh_kl=max(abs(x['fresh_behaviour_kl']) for x in u)))
    upstream=Path('/workspace/disco-sokoban/vendor/disco_rl')
    installed=Path(importlib.import_module('disco_rl').__file__).parent
    count=0
    for source in (upstream/'disco_rl').rglob('*.py'):
        rel=source.relative_to(upstream)
        assert source.read_bytes()==subprocess.check_output(['git','-C',str(upstream),'show','HEAD:'+str(rel)])
        assert source.read_bytes()==(installed/source.relative_to(upstream/'disco_rl')).read_bytes();count+=1
    weights=upstream/'disco_rl/update_rules/weights/disco_103.npz'
    assert digest(weights)=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    with np.load(weights,allow_pickle=False) as w:
        assert len(w.files)==42 and all(np.isfinite(w[k]).all() for k in w.files)
    # Components shared with the earlier diagnosis must remain unchanged.
    old=json.loads(Path('/workspace/disco-diagnostics/results/diagnostics/source_manifest.json').read_text())
    for name in ['env.py','disco.py','common.py','networks.py']:
        assert digest(Path('diagnostics')/name)==old['source_sha256']['diagnostics/'+name],name
    for scope in [root,root/'original_cadence']:
        decisions=json.loads((scope/'extension_decisions.json').read_text())
        assert not any(d['extended_to_200k'] for d in decisions),'Handle qualifying extended results explicitly before declaring complete'
    report=dict(completed_primary_runs=18,completed_original_cadence_runs=6,total_physical_steps=total_steps,
        total_optimizer_steps=total_updates,all_fresh_entries_current_policy=True,all_forced_entries_distinct=True,
        all_checked_updates_finite=True,all_parameters_changed=True,original_source_files_verified=count,
        official_weight_tensors=42,weights_sha256=digest(weights),shared_diagnostic_components_unchanged=True,
        source_sha256={str(p):digest(p) for p in sorted(Path('diagnostics').glob('*')) if p.is_file()},
        dataset_sha256=digest('data/two_box/levels.npz'),runs=records,model_sha256=models)
    (root/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (root/'runtime-freeze.txt').write_text(subprocess.check_output(['/workspace/disco-diagnostics/venv/bin/python','-m','pip','freeze'],text=True))
    print('STUDY_VERIFIED',len(records),total_steps,total_updates,count,flush=True)
if __name__=='__main__':verify()
