"""Extend only native-LR fixed tasks with measured early improvement."""
import json
from pathlib import Path
from diagnostics.disco import run
from diagnostics.common import save

def extend():
    root=Path('results/diagnostics');decisions=[]
    for task in ['fixed_one','fixed_two']:
        paths=sorted(root.glob(f'{task}__disco__mlp__0.0003__seed*__sparse__explicit/result.json'))
        runs=[json.loads(p.read_text()) for p in paths]
        assert len(runs)==3
        changes=[r['history'][-1]['evaluation']['success_rate']-r['history'][0]['evaluation']['success_rate'] for r in runs]
        justified=sum(changes)/3>.1
        decision=dict(task=task,mean_early_improvement=sum(changes)/3,by_seed=changes,extend_to_200k=justified,
            rule='Extend only if mean paired evaluation success gain at 50k exceeds 0.10; fixed before reading two-box outcomes')
        decisions.append(decision);save(root/'extension_decisions.json',decisions)
        if justified:
            # Deterministic replay of the first 50k, followed by extension. No restart
            # from a policy-only checkpoint with lost replay/RNG/meta state.
            run(task,.0003,[0,1,2],200000,root/'extended')
            for p,r in zip(paths,runs):
                new=json.loads((root/'extended'/p.parent.name/'result.json').read_text())
                prefix=next(h for h in new['history'] if 50000<=h['steps']<50100)
                assert prefix['evaluation']==r['history'][-1]['evaluation']
                assert prefix['train']==r['history'][-1]['train']
                assert prefix['updates']==r['history'][-1]['updates']
            decision['reproduced_50k_prefix_exactly']=True
            save(root/'extension_decisions.json',decisions)
    # PPO gains on the repeated two-box puzzle justify a longer environment control.
    from diagnostics.ppo import run as ppo_run
    paths=sorted(root.glob('fixed_two__ppo__seed*/result.json'))
    runs=[json.loads(p.read_text()) for p in paths]
    changes=[r['history'][-1]['evaluation']['success_rate']-r['history'][0]['evaluation']['success_rate'] for r in runs]
    justified=len(runs)==3 and all(x>.02 for x in changes) and sum(changes)/3>.05
    decision=dict(task='fixed_two',algorithm='ppo',by_seed=changes,extend_to_200k=justified,
        rule='PPO environment check: each seed gains >0.02 and mean gain >0.05 at 50k')
    decisions.append(decision);save(root/'extension_decisions.json',decisions)
    if justified:
        ppo_run('fixed_two',[0,1,2],200000,root/'extended')
        for p,r in zip(paths,runs):
            new=json.loads((root/'extended'/p.parent.name/'result.json').read_text())
            prefix=next(h for h in new['history'] if 50000<=h['steps']<52000)
            assert prefix['evaluation']==r['history'][-1]['evaluation']
            assert prefix['train']==r['history'][-1]['train']
        decision['reproduced_50k_prefix_exactly']=True;save(root/'extension_decisions.json',decisions)
if __name__=='__main__':extend()
