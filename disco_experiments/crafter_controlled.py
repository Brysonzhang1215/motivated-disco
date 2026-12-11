"""Three frozen-rule arms, paired by fresh-agent seed and held-out worlds."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import jax
import numpy as np
from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.crafter_native import actor_fn, score
from disco_experiments.crafter_pilot import atomic, build, digest, restore, world_group
from disco_experiments.crafter_transfer import heldout, transfer


ARMS=('baseline','further','hybrid')
LABELS=dict(baseline='Original Disco103',further='Further-trained Disco103',hybrid='Motivated Disco')
SEEDS=(0,1,2)


def milestones(base,limit):
    if limit<1_000_000 or limit>20_000_000 or limit%2:
        raise ValueError('Use a common physical-action budget between 1M and 20M divisible by two')
    return sorted({step for step in (*base,*range(1_000_000,20_000_001,1_000_000),limit) if step<=limit})


def auc(rows,key):
    xs=np.array([r['moves'] for r in rows],float)
    if xs[0]!=0 or not np.all(np.diff(xs)>0):
        raise ValueError('Missing or unordered learning-curve milestones')
    ys=np.array([r['development'][key] for r in rows])
    return float(np.sum(np.diff(xs)*(ys[:-1]+ys[1:])*.5)/xs[-1])


def metrics(d):
    return dict(training_score=d['training']['score'],training_return=d['training']['native_return'],
                heldout_score=d['heldout']['score'],heldout_return=d['heldout']['native_return'],
                dev_score_auc=auc(d['milestones'],'score'),
                dev_return_auc=auc(d['milestones'],'native_return'))


def paired(values):
    return dict(by_seed=list(map(float,values)),mean=float(np.mean(values)),
                sample_sd=float(np.std(values,ddof=1)))


def compare(c,out,worlds,expected):
    trials={}
    detail={}
    curves={}
    repeats={}
    for seed in SEEDS:
        by_arm={}
        for arm in ARMS:
            folder=out/arm/f'seed-{seed}'
            d=json.loads((folder/'result.json').read_text())
            if (d['arm'],d['seed'],d['moves'],d['updates'])!=(arm,seed,c['fresh_actions'],
                    1+(c['fresh_actions']-c['first_update'])//c['actions_per_update']):
                raise ValueError(f'Budget or seed mismatch at {folder}')
            if d['rule_digest']!=expected[arm]['rule'] or d['reward_digest']!=expected[arm]['reward']:
                raise ValueError(f'Incorrect frozen weights at {folder}')
            if [r['moves'] for r in d['milestones']]!=c['milestones']:
                raise ValueError(f'Missing curve milestones at {folder}')
            params=restore(folder/'policy.pkl')
            assert digest(params)==d['policy_digest']
            for split in ('training','heldout'):
                assert score(d[split+'_episodes'])==d[split]
            ids=[e['seed'] for e in d['heldout_episodes']]
            assert ids==list(range(4_000_000,4_000_000+c['heldout_worlds']))
            repeated=heldout(params,actor_fn(build(c,arm=='hybrid')),worlds,c['heldout_worlds'],seed)
            assert [e['seed'] for e in repeated]==ids
            assert digest(params)==d['policy_digest']
            # Native Crafter samples despawn candidates from object sets. Their
            # iteration order can differ across processes even with fixed seeds.
            repeats[f'{arm}-{seed}']=dict(
                episodes=repeated,summary=score(repeated),
                identical_episode_records=sum(a==b for a,b in zip(d['heldout_episodes'],repeated,strict=True)))
            by_arm[arm]=d
            detail[f'{arm}-{seed}']=metrics(d)
            curves[f'{arm}-{seed}']=d['milestones']
        assert len({d['initial_digest'] for d in by_arm.values()})==1
        trials[seed]=by_arm
    contrasts={}
    for x,y in [('hybrid','further'),('further','baseline'),('hybrid','baseline')]:
        contrasts[f'{x}_minus_{y}']={m:paired([detail[f'{x}-{seed}'][m]-detail[f'{y}-{seed}'][m]
                                      for seed in SEEDS]) for m in detail[f'{x}-0']}
    means={arm:{m:float(np.mean([detail[f'{arm}-{seed}'][m] for seed in SEEDS]))
                for m in detail[f'{arm}-0']} for arm in ARMS}
    achievement_rates={split:{arm:{name:paired([trials[s][arm][split]['achievement_percent'][name] for s in SEEDS])
                                for name in trials[0][arm][split]['achievement_percent']} for arm in ARMS}
                       for split in ('training','heldout')}
    repeat_means={arm:{key:float(np.mean([repeats[f'{arm}-{s}']['summary'][key] for s in SEEDS]))
                       for key in ('score','native_return')} for arm in ARMS}
    outdata=dict(seeds=SEEDS,fresh_actions=c['fresh_actions'],weights=expected,per_seed=detail,
                 means=means,paired_differences=contrasts,curves=curves,achievement_rates=achievement_rates,
                 heldout_repeats=repeats,heldout_repeat_means=repeat_means)
    atomic(out/'comparison.json',outdata)
    primary=contrasts['hybrid_minus_further']['training_score']
    labels=dict(training_score='Training achievement score (points)',
                training_return='Training external return per episode',
                heldout_score='Held-out achievement score (points)',
                heldout_return='Held-out external return per episode',
                dev_score_auc='Learning speed, development achievement score (points)',
                dev_return_auc='Learning speed, development external return')
    lines=['# Three controlled Crafter comparisons','',
           f"At {c['fresh_actions']:,} actions per fresh agent, Motivated Disco minus further-trained Disco103 was {primary['mean']:+.3f} achievement-score points on average. Paired differences for seeds 0, 1 and 2 were "+', '.join(f'{v:+.3f}' for v in primary['by_seed'])+'.','',
           'Both discovery arms began from DeepMind’s released rule and used 12.8M native actions each. Original Disco103 used its released weights throughout. Generalization was evaluated on the same 128 held-out world seeds per policy. Three fresh-agent seeds share one matched discovery seed, so discovery-seed variability remains unmeasured.','',
           'The primary outcome was the Crafter achievement score across all completed fresh-agent training episodes. The score combines the percentages of episodes that unlocked each of the 22 achievements. External return is the native environment reward summed within each completed episode. Each seed has equal weight in the tables.','',
           '| Mean across three seeds | Original | Further-trained | Motivated |','|---|---:|---:|---:|']
    for m in detail['baseline-0']:
        lines.append('| '+labels[m]+' | '+' | '.join(f'{means[a][m]:.3f}' for a in ARMS)+' |')
    lines+=['','## Hybrid minus further-trained Disco103','',
            'Positive differences favor Motivated Disco. The sample standard deviation measures variation across the three paired fresh-agent seeds. This contrast evaluates the full hybrid, including its extra context input to the Disco rule.','',
            '| Paired difference | Seed 0 | Seed 1 | Seed 2 | Mean | Sample SD |',
            '|---|---:|---:|---:|---:|---:|']
    for m, diffs in contrasts['hybrid_minus_further'].items():
        lines.append('| '+labels[m]+' | '+' | '.join(f'{v:+.3f}' for v in diffs['by_seed'])+
                     f" | {diffs['mean']:+.3f} | {diffs['sample_sd']:.3f} |")
    lines+=['','Learning speed is the trapezoidal area under the development score or return curve divided by elapsed training actions. The 16 development worlds are disjoint from the 128 final worlds.','',
            '## Repeat evaluation on the same held-out worlds','',
            'Each saved policy passed its parameter hash check and ran a second time with the original 128 world seeds and action-sampling seeds. Native Crafter iterates a set of creatures when choosing a despawn candidate, so seeded episodes can vary between executions. The earlier tables use the first pass. The comparison JSON includes the repeat episode records, all 22 achievement rates from the first pass, and the original learning curves.','',
            '| Held-out measure by pass | Original | Further-trained | Motivated |','|---|---:|---:|---:|']
    for key,metric in [('score','Achievement score'),('native_return','Mean external return')]:
        original_key='heldout_score' if key=='score' else 'heldout_return'
        for trial,values in [('First pass',[means[a][original_key] for a in ARMS]),
                             ('Repeat',[repeat_means[a][key] for a in ARMS])]:
            lines.append('| '+metric+', '+trial.lower()+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','','| Held-out episodes unlocking the achievement (%) | Original | Further-trained | Motivated |','|---|---:|---:|---:|']
    for name in sorted(achievement_rates['heldout']['baseline']):
        lines.append('| '+name+' | '+' | '.join(f"{achievement_rates['heldout'][a][name]['mean']:.2f}" for a in ARMS)+' |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def weights(directory,external):
    protocol=json.loads((directory/'protocol.json').read_text())
    assert protocol['released_sha256']==weight_sha256()
    d=json.loads((directory/'discovery.json').read_text())
    assert (d['lifetimes'],d['windows'],d['physical_moves'],d['inner_updates'])==(256,4096,12800000,40960)
    assert bool(d['reward_digest'])!=external
    if external:
        assert d['rule_architecture']=='disco103' and d['reward_source']=='native'
        assert d['released_rule_digest']==digest(load_disco103())!=d['rule_digest']
    return dict(rule=d['rule_digest'],reward=d['reward_digest'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','compare'])
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--budget',type=int,required=True)
    p.add_argument('--hybrid-discovery',type=Path,required=True)
    p.add_argument('--external-discovery',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume-from',type=Path,help='Previous shorter comparison with the same protocol')
    args=p.parse_args()
    pause_after=args.output/'pause-after-seed'
    if args.mode=='train' and args.seed is not None and pause_after.is_file():
        last_seed=int(pause_after.read_text().strip())
        if args.seed>last_seed:
            atomic(args.output/'paused.json',dict(completed_through_seed=last_seed,
                   next_seed=args.seed,next_arm=args.arm))
            raise SystemExit(75)
    if jax.devices()[0].platform!='gpu': raise RuntimeError('Crafter experiments run on Runpod GPUs')
    c=json.loads((ROOT/'configs/crafter_pilot.json').read_text())
    c['fresh_actions']=args.budget
    c['milestones']=milestones(c['milestones'],args.budget)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    protocol=dict(agent=c,seeds=SEEDS,arms=ARMS,original_sha256=weight_sha256(),
                  primary='hybrid_minus_further.training_score',development_worlds=16,
                  generalization_worlds=128)
    manifest=out/'controlled-protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError('The comparison directory already has a different protocol')
    if not manifest.exists(): atomic(manifest,protocol)
    if args.resume_from is not None:
        old=json.loads((args.resume_from/'controlled-protocol.json').read_text())
        desired=json.loads(json.dumps(protocol))
        old_steps=old['agent'].pop('fresh_actions')
        new_steps=desired['agent'].pop('fresh_actions')
        old_marks=old['agent'].pop('milestones')
        new_marks=desired['agent'].pop('milestones')
        if old!=desired or old_steps>=new_steps or old_marks!=[m for m in new_marks if m<=old_steps]:
            raise ValueError('Resume source must be a shorter prefix of this comparison')
    directories=dict(hybrid=args.hybrid_discovery,further=args.external_discovery)
    with ExitStack() as stack:
        worlds=world_group(stack,c['actor_streams'])
        if args.mode=='train':
            if args.arm is None or args.seed is None: p.error('train requires --arm and --seed')
            baseline=args.arm=='baseline'
            expected=(dict(rule=digest(load_disco103()),reward=None) if baseline
                      else weights(directories[args.arm],args.arm=='further'))
            c['training_seed']=args.seed
            folder=out/args.arm/f'seed-{args.seed}'
            if (folder/'result.json').exists():
                d=json.loads((folder/'result.json').read_text())
                assert (d['moves'],d['seed'],d['rule_digest'],d['reward_digest'])==(args.budget,args.seed,expected['rule'],expected['reward'])
                assert digest(restore(folder/'policy.pkl'))==d['policy_digest']
                return
            if args.resume_from and not (folder/'training.pkl').exists():
                from shutil import copyfile
                from os import replace
                old=args.resume_from/args.arm/f'seed-{args.seed}'
                d=json.loads((old/'result.json').read_text())
                assert (d['moves'],d['seed'],d['arm'])==(old_steps,args.seed,args.arm)
                folder.mkdir(parents=True,exist_ok=True)
                temp=folder/'training.pkl.import'
                copyfile(old/'training.pkl',temp)
                replace(temp,folder/'training.pkl')
            dev=world_group(stack,c['actor_streams'])
            transfer(c,out,worlds,args.arm,development=dev,folder=folder,
                     discovery_dir=directories.get(args.arm))
            d=json.loads((folder/'result.json').read_text())
            assert (d['rule_digest'],d['reward_digest'])==(expected['rule'],expected['reward'])
        else:
            expected={a:weights(path,a=='further') for a,path in directories.items()}
            expected['baseline']=dict(rule=digest(load_disco103()),reward=None)
            compare(c,out,worlds,expected)


if __name__=='__main__':
    main()
