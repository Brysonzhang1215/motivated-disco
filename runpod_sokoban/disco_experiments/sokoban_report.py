"""Compact Sokoban pilot results; no substitution of partial progress for solves."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(directory):
    root=Path(directory)
    result=json.loads((root/'result.json').read_text())
    manifest=json.loads((root/'manifest.json').read_text())
    config=manifest['config']
    num_boxes=config.get('num_boxes',4)
    encoder=(f"Scaled IMPALA{config.get('channels')}/FC{config.get('embedding_size')}" if config.get('encoder')=='scaled_impala' else f"MLP{'x'.join(map(str,config.get('dense',[512,512])))}")
    if not result['completed']: raise ValueError('Run is incomplete')
    baseline=result['baseline'];history=result['history']
    last=history[-1]['validation']
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    x=[0]+[h['physical_steps'] for h in history]
    for label,color in [('sampled','#7054d2'),('greedy','#07857d')]:
        values=[h['validation'][label] for h in history]
        for ax,key,multiplier in zip(axes,['solve_rate','mean_max_boxes','mean_return'],[100,1,1]):
            y=([baseline['untrained'][key]] if label=='sampled' else [])+[v[key] for v in values]
            xx=x if label=='sampled' else x[1:]
            ax.plot(xx,np.asarray(y)*multiplier,label=label.capitalize(),color=color,lw=2)
    for ax,key,mul,title in zip(axes,['solve_rate','mean_max_boxes','mean_return'],[100,1,1],
                               ['Held-out solved levels (%)',f'Maximum boxes on targets (of {num_boxes})','Held-out true task return']):
        ax.axhline(baseline['random'][key]*mul,color='#888',ls='--',label='Random')
        ax.set(xlabel='Physical training steps',title=title)
        ax.ticklabel_format(axis='x',style='sci',scilimits=(6,6))
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    solve_max=max(baseline['random']['solve_rate'],baseline['untrained']['solve_rate'],
                  max(h['validation'][mode]['solve_rate'] for h in history for mode in ['sampled','greedy']))
    axes[0].set_ylim(0,max(5,100*solve_max+2))
    axes[1].set_ylim(0,num_boxes)
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle(f'{num_boxes}-box Sokoban · Disco103 · one-seed development pilot')
    fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)
    b=baseline['untrained'];f=last['sampled']
    lines=['# Sokoban pilot','',
        f"Disco103, {encoder}; {config.get('frame_stack',1)} frame(s). {result['physical_steps']:,} training steps; {result['wall_seconds']/60:.1f} minutes; one seed. {config['train_levels']} training levels, {config['validation_levels']} disjoint validation levels, {num_boxes} boxes and a 120-step limit.",'',
        '| Validation metric | Untrained | Trained |','|---|---:|---:|',
        f"| Solved levels | {100*b['solve_rate']:.1f}% | {100*f['solve_rate']:.1f}% |",
        f"| Maximum boxes on targets | {b['mean_max_boxes']:.2f}/{num_boxes} | {f['mean_max_boxes']:.2f}/{num_boxes} |",
        f"| Task return | {b['mean_return']:.2f} | {f['mean_return']:.2f} |",'',
        f"Final greedy solve rate: {100*last['greedy']['solve_rate']:.1f}%. Training-level greedy solve rate: {100*last['train_greedy']['solve_rate']:.1f}%.",'',
        f"Box placement is a diagnostic, not puzzle success. This pilot is not a statistical method comparison. All Disco103 heads/rule retained; {config['actor_streams']} actor streams, batch{config['replay_batch']}, {config.get('fresh_trajectories',0)} fresh trajectories per batch. Nominal reuse {config['replay_batch']/config['actor_streams']:g}.",'',
        'Full original Disco103 rule and heads; encoder fidelity to the published Sokoban backbone is unverified.','',
        ('Two-box curriculum is an explicitly easier development stage, not an official four-box benchmark result.' if num_boxes==2 else ''),'',
        '![Curves](learning_curves.png)','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(completed=result['completed'],physical_steps=result['physical_steps'],
                          wall_seconds=result['wall_seconds'],initial=b,final=last),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',nargs='?',default='results/sokoban')
    report(p.parse_args().directory)

if __name__=='__main__': main()
