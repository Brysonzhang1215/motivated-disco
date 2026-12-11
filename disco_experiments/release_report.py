"""Concise, seed-level stage-1 report and learning curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from disco_experiments.runner import save_json


def report(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    config=manifest['config']
    fig,axes=plt.subplots(1,len(config['tasks']),figsize=(10,3.7),squeeze=False,layout='constrained')
    summaries=[]
    for task,ax in zip(config['tasks'],axes[0]):
        runs=[]
        for seed in config['seeds']:
            p=directory/f"{task['name']}__seed{seed}.json"
            r=json.loads(p.read_text())
            if not r['completed']: raise ValueError(f'Incomplete run: {p}')
            runs.append(r)
            x=[0]+[h['physical_steps'] for h in r['history']]
            y=[r['initial']['sampled']]+[h['sampled_catch_rate'] for h in r['history']]
            ax.plot(x,np.array(y)*100,label=f'Seed {seed}',linewidth=1.8)
        initial=np.array([r['initial']['sampled'] for r in runs])
        final=np.array([r['final']['sampled']['rate'] for r in runs])
        greedy=np.array([r['final']['greedy']['rate'] for r in runs])
        row=dict(task=task['name'],seeds=len(runs),initial_sampled_mean=float(initial.mean()),
                 final_sampled_mean=float(final.mean()),final_sampled_range=[float(final.min()),float(final.max())],
                 final_greedy_mean=float(greedy.mean()),total_wall_seconds=sum(r['wall_seconds'] for r in runs),
                 total_physical_steps=sum(r['physical_steps'] for r in runs),
                 maximum_sampled_rss_mib=max(max([r['rss_mib']]+[h['rss_mib'] for h in r['history']]) for r in runs),
                 all_policies_changed=all(r['parameter_change_l2']>0 for r in runs))
        summaries.append(row)
        ax.axhline(100/task['columns'],color='#888888',ls='--',lw=1,label='Random expectation')
        ax.set(title=task['name'].replace('_',' ').title(),xlabel='Physical training steps',ylabel='Sampled-policy catch rate (%)',ylim=(0,102))
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Official Disco103 · full released agent architecture · CPU')
    fig.savefig(directory/'learning_curves.png',dpi=180)
    plt.close(fig)
    result=dict(tasks=summaries,total_wall_seconds=sum(r['total_wall_seconds'] for r in summaries),
                total_physical_steps=sum(r['total_physical_steps'] for r in summaries))
    save_json(directory/'summary.json',result)
    lines=['# Stage 1 results','',
           'Official Disco103; full MLP512×512/action-LSTM128, all heads, original optimizer and replay. Three independent policy seeds per task; 1,024 held-out episodes per evaluation.','',
           '| Task | Initial catch | Final catch | Final seed range |',
           '|---|---:|---:|---:|']
    for r in summaries:
        lo,hi=r['final_sampled_range']
        lines.append(f"| {r['task']} | {100*r['initial_sampled_mean']:.1f}% | {100*r['final_sampled_mean']:.1f}% | {100*lo:.1f}–{100*hi:.1f}% |")
    lines+=['',f"Total training/evaluation runtime: {result['total_wall_seconds']/60:.1f} minutes. Rule weights remain frozen; fresh policies train. Seed range is not a confidence interval. Catch 12×12 is a variant of the same task family.",'',
            '![Learning curves](learning_curves.png)','',
            'Exact settings, per-seed outcomes and trained policies are saved here. This verifies learning on Catch; it does not establish performance on harder benchmarks.','']
    (directory/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',default='results/stage1')
    report(parser.parse_args().directory)

if __name__=='__main__': main()
