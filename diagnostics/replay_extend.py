"""Curve-gated exact-state continuations, with a matched uniform control."""
import json
from pathlib import Path
from diagnostics.common import save
from diagnostics.replay_staleness import run_task

def extend(root='results/replay_staleness', tasks=('fixed_two','randomized_two'), fresh_counts=(0,2,8), collections=4):
    root=Path(root);decisions=[]
    for task in tasks:
        eligible=[]
        for n in fresh_counts:
            rows=[json.loads((root/f'{task}__fresh{n}__seed{s}'/'result.json').read_text()) for s in [0,1,2]]
            gain=[r['history'][-1]['evaluation']['success_rate']-r['history'][0]['evaluation']['success_rate'] for r in rows]
            qualifies=all(x>0 for x in gain) and sum(gain)/3>=.05
            decisions.append(dict(task=task,fresh_trajectories=n,gain_by_seed=gain,mean_gain=sum(gain)/3,
                qualifies=qualifies,criterion='Every seed improves from untrained, and mean paired gain >=5 percentage points; screening only, not a significance test'))
            if qualifies:eligible.append(n)
        if eligible:
            # A uniform control is always extended with an improving fresh arm.
            selected=sorted(set(eligible+[0]))
            for d in decisions:
                if d['task']==task:d['extended_to_200k']=d['fresh_trajectories'] in selected
            save(root/'extension_decisions.json',decisions)
            run_task(task,physical_steps=200000,out=root/'extended',fresh_counts=selected,resume_root=root,collections_per_update=collections)
        else:
            for d in decisions:
                if d['task']==task:d['extended_to_200k']=False
            save(root/'extension_decisions.json',decisions)
    return decisions
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/replay_staleness');p.add_argument('--tasks',nargs='+',default=['fixed_two','randomized_two']);p.add_argument('--fresh',nargs='+',type=int,default=[0,2,8]);p.add_argument('--collections',type=int,default=4)
    a=p.parse_args();extend(a.root,a.tasks,a.fresh,a.collections)
