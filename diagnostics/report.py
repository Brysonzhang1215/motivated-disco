"""Rebuild all figures and summary tables solely from measured result JSON."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from diagnostics.common import save

def report(root='results/diagnostics'):
    root=Path(root);runs=[json.loads(p.read_text()) for p in root.glob('*/result.json')]
    groups=defaultdict(list)
    for r in runs:
        c=r['config'];groups[(c['task'],c['algorithm'],c.get('encoder','mlp'),c['learning_rate'],c.get('reward','sparse'),c.get('reset','explicit'))].append(r)
    summary=[];raw=[]
    for k,rs in sorted(groups.items()):
        vals=lambda field,phase:[r['history'][phase][field]['success_rate'] for r in rs]
        ev=vals('evaluation',-1);tr=vals('train',-1);base=vals('evaluation',0)
        row=dict(task=k[0],algorithm=k[1],encoder=k[2],learning_rate=k[3],reward=k[4],reset=k[5],seeds=[r['config']['seed'] for r in rs],
            evaluation_initial=float(np.mean(base)),evaluation_final=float(np.mean(ev)),evaluation_by_seed=ev,
            evaluation_sd=float(np.std(ev,ddof=1)) if len(ev)>1 else None,train_final=float(np.mean(tr)),train_by_seed=tr,
            external_return=float(np.mean([r['history'][-1]['evaluation']['external_return'] for r in rs])),
            greedy_final=float(np.mean([r['history'][-1]['greedy']['success_rate'] for r in rs])),
            total_online_successes=sum(sum(h['successful_episodes'] for h in r['history']) for r in rs),
            final_steps=[r['history'][-1]['steps'] for r in rs],parameter_change=[r['parameter_change_norm'] for r in rs])
        summary.append(row)
        for r in rs:
            for h in r['history']:
                raw.append(dict(task=k[0],algorithm=k[1],encoder=k[2],lr=k[3],reward=k[4],reset=k[5],seed=r['config']['seed'],budget=r['config']['steps'],steps=h['steps'],
                    train_success=h['train']['success_rate'],eval_success=h['evaluation']['success_rate'],greedy_success=h['greedy']['success_rate'],
                    online_success=h['online_success'],successful_episodes=h['successful_episodes'],episodes=h['episodes'],external_return=h['external_return'],
                    deadlock_frequency=h['deadlock_frequency'],terminal_boxes=h['terminal_boxes'],**h['metrics']))
    save(root/'summary.json',summary)
    if raw:
        fields=list(dict.fromkeys(k for r in raw for k in r))
        with (root/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(raw)
    fig,axes=plt.subplots(3,2,figsize=(12,11),sharex=True,sharey=False)
    colors={.0001:'#3887be',.0003:'#e57c25',.0005:'#7754a6'}
    for i,task in enumerate(['fixed_one','fixed_two','randomized_two']):
        for k,rs in groups.items():
            if k[0]!=task or k[2]!='mlp' or k[4:]!=('sparse','explicit'):continue
            label='PPO 3e-4' if k[1]=='ppo' else f'Disco {k[3]:g}'
            color='#29945f' if k[1]=='ppo' else colors[k[3]]
            for j,field in enumerate(['train','evaluation']):
                x=np.array([[h['steps'] for h in r['history']] for r in rs]).mean(0)
                y=np.array([[h[field]['success_rate'] for h in r['history']] for r in rs]);mu=y.mean(0)
                sd=y.std(0,ddof=1) if len(rs)>1 else np.zeros_like(mu)
                axes[i,j].plot(x,mu,label=label,color=color);axes[i,j].fill_between(x,np.maximum(0,mu-sd),np.minimum(1,mu+sd),color=color,alpha=.12)
        for j in range(2):
            axes[i,j].set_title(task.replace('_',' ')+' — '+('training boards' if j==0 else 'evaluation boards'))
            axes[i,j].set_ylim(-.01, [1.02,.30,.10][i]);axes[i,j].grid(alpha=.2);axes[i,j].set_ylabel('Success rate');axes[i,j].legend(fontsize=8)
    for a in axes[-1]:a.set_xlabel('Physical environment steps')
    fig.suptitle('Measured short diagnostics · completion-only reward · mean ± seed SD\nFixed evaluation repeats the training puzzle; randomized evaluation is held out',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(root/'success_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    specs=[('entropy','Policy entropy'),('pi_hat_entropy','Target-policy entropy'),('behaviour_kl','Behaviour → current KL'),
           ('global_gradient_norm','Gradient norm'),('global_update_norm','Update norm'),('success_logp_delta','Log-probability change on solving actions')]
    for ax,(metric,title) in zip(axes.ravel(),specs):
        for k,rs in groups.items():
            if k[0]!='randomized_two' or k[1]!='disco' or k[2]!='mlp' or k[4:]!=('sparse','explicit'):continue
            y=np.array([[h['metrics'][metric] for h in r['history'][1:]] for r in rs]);x=np.array([[h['steps'] for h in r['history'][1:]] for r in rs]).mean(0)
            ax.plot(x,y.mean(0),label=f'{k[3]:g}',color=colors[k[3]])
        ax.set_title(title);ax.grid(alpha=.2);ax.legend(fontsize=8)
        ax.set_xticks([10000,25000,50000],['10k','25k','50k']);ax.set_xlabel('Physical environment steps')
    fig.suptitle('Randomized two-box learner diagnostics · interval averages',fontsize=13);fig.tight_layout();fig.savefig(root/'learner_diagnostics.png',dpi=170);plt.close(fig)
    extended=[json.loads(p.read_text()) for p in (root/'extended').glob('*/result.json')]
    extension_summary=[]
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,task,algorithm in zip(axes,['fixed_one','fixed_two'],['disco','ppo']):
        rs=[r for r in extended if r['config']['task']==task and r['config']['algorithm']==algorithm]
        if rs:
            y=np.array([[h['evaluation']['success_rate'] for h in r['history']] for r in rs]);x=np.array([[h['steps'] for h in r['history']] for r in rs]).mean(0)
            mu=y.mean(0);sd=y.std(0,ddof=1)
            ax.plot(x,mu,label=f'{algorithm} 3e-4');ax.fill_between(x,np.maximum(0,mu-sd),np.minimum(1,mu+sd),alpha=.15)
            extension_summary.append(dict(task=task,algorithm=algorithm,steps=[r['history'][-1]['steps'] for r in rs],
                evaluation_by_seed=y[:,-1].tolist(),evaluation_final=float(mu[-1]),
                training_final=float(np.mean([r['history'][-1]['train']['success_rate'] for r in rs])),
                greedy_final=float(np.mean([r['history'][-1]['greedy']['success_rate'] for r in rs]))))
        ax.set_title(task.replace('_',' '));ax.set_xlabel('Physical environment steps');ax.set_ylim(0,1.02);ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Evaluation success rate');fig.suptitle('Curve-gated extensions · same settings and exact 50k prefix · mean ± seed SD')
    fig.tight_layout();fig.savefig(root/'extensions.png',dpi=170);plt.close(fig);save(root/'extensions_summary.json',extension_summary)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    conditions=[('fixed_one',[('mlp','sparse','explicit'),('mlp','sparse','official'),('mlp','dense','explicit')],['Sparse / explicit','Sparse / immediate','Dense / explicit']),
        ('fixed_two',[('mlp','sparse','explicit'),('cnn','sparse','explicit')],['MLP','CNN']),
        ('randomized_two',[('mlp','sparse','explicit'),('cnn','sparse','explicit'),('mlp','dense','explicit')],['MLP sparse','CNN sparse','MLP dense'])]
    for ax,(task,conds,labels) in zip(axes,conditions):
        means=[];std=[];initial=[]
        for enc,rew,reset in conds:
            rs=groups.get((task,'disco',enc,.0003,rew,reset),[])
            vals=[r['history'][-1]['evaluation']['success_rate'] for r in rs]
            means.append(np.mean(vals) if vals else np.nan);std.append(np.std(vals,ddof=1) if len(vals)>1 else 0)
            initial.append(np.mean([r['history'][0]['evaluation']['success_rate'] for r in rs]) if rs else np.nan)
        ax.bar(np.arange(len(conds)),means,yerr=std,capsize=3,color='#3887be',alpha=.8,label='Final 50k')
        ax.scatter(np.arange(len(conds)),initial,facecolors='none',edgecolors='black',label='Initial',zorder=3)
        ax.set_xticks(np.arange(len(conds)),labels,rotation=15,ha='right');ax.set_title(task.replace('_',' '));ax.grid(axis='y',alpha=.2);ax.set_ylim(0,[1.05,.3,.1][list(axes).index(ax)])
    axes[0].set_ylabel('Evaluation success rate');axes[0].legend();fig.suptitle('One-factor Disco checks at fixed LR 3e-4 · three seeds · error bars are seed SD')
    fig.tight_layout();fig.savefig(root/'ablations.png',dpi=170);plt.close(fig)
    for r in extended:
        c=r['config']
        for h in r['history']:
            raw.append(dict(task=c['task'],algorithm=c['algorithm'],encoder=c.get('encoder','mlp'),lr=c['learning_rate'],reward=c['reward'],reset=c['reset'],
                seed=c['seed'],budget=c['steps'],steps=h['steps'],train_success=h['train']['success_rate'],eval_success=h['evaluation']['success_rate'],
                greedy_success=h['greedy']['success_rate'],online_success=h['online_success'],successful_episodes=h['successful_episodes'],episodes=h['episodes'],
                external_return=h['external_return'],deadlock_frequency=h['deadlock_frequency'],terminal_boxes=h['terminal_boxes'],**h['metrics']))
    fields=list(dict.fromkeys(k for r in raw for k in r))
    with (root/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(raw)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':report()
