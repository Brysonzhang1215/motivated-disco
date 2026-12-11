"""Lifetime-unit paired inference and reproducible static figures."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from disco_experiments.runner import save_json
from disco_experiments.envs import empty_rooms_map

COLORS = {'random': '#778599', 'actor_critic': '#07857d', 'disco': '#7054d2'}
LABELS = {'random': 'Uniform random', 'actor_critic': 'Official actor–critic', 'disco': 'Official Disco103'}


def interval(x, rng, draws=20000):
    """Percentile bootstrap of INDEPENDENT LIFETIMES, never episodes."""
    x = np.asarray(x)
    means = x[rng.integers(0,len(x),(draws,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()), ci95=np.quantile(means,[.025,.975]).tolist(), n=len(x))


def paired_test(delta):
    # Exact two-sided sign-flip randomization on paired lifetime returns when
    # feasible; Monte Carlo with +1 correction otherwise. No episode pseudoreps.
    delta = np.asarray(delta)
    observed = abs(delta.mean())
    if len(delta) <= 18:
        patterns = np.arange(2**len(delta))[:,None]
        signs = 2*((patterns >> np.arange(len(delta))) & 1)-1
        return float(np.mean(np.abs((signs*delta).mean(axis=1)) >= observed - 1e-12))
    rng = np.random.default_rng(8128)
    count, total = 0, 100000
    for _ in range(20):
        signs = rng.choice([-1,1],(total//20,len(delta)))
        count += np.sum(np.abs((signs*delta).mean(axis=1)) >= observed-1e-12)
    return float((count+1)/(total+1))


def analyze(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    config = manifest['config']
    rng = np.random.default_rng(8675309)
    data, results = {}, {'study':manifest['study'],'environments':{},'paired_comparisons':[]}
    figure, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,name in enumerate(config['environments']):
        env_data = {}
        for rule in config['algorithms']:
            path = directory/f'{name}__{rule}'
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
                d = {k:f[k] for k in f.files}
            meta = json.loads(path.with_suffix('.json').read_text())
            if not meta['full_lifetimes_complete']:
                raise ValueError('Incomplete lifetimes cannot enter the analysis')
            assert np.all(d['lengths'] > 0)
            assert np.all(d['physical_steps'] == d['lengths'].sum(axis=1))
            data[(name,rule)] = d
            returns = d['returns']
            units = returns.sum(axis=1)
            tail = max(1,returns.shape[1]//5)
            env_data[rule] = dict(lifetime_return=interval(units,rng),
                                 early_episode_return=interval(returns[:,:tail].mean(axis=1),rng),
                                 late_episode_return=interval(returns[:,-tail:].mean(axis=1),rng),
                                 physical_steps=meta['physical_steps'],
                                 wall_seconds=meta['wall_seconds'], rss_mib=meta['rss_mib'])
            if name == 'random_abc':
                env_data[rule]['object_visit_fractions'] = [float((d['choices']==a).mean()) for a in range(3)]
                env_data[rule]['timeout_fraction'] = float((d['choices']==-1).mean())
                env_data[rule]['perfect_information_ceiling'] = float((returns.shape[1]*d['values'].max(axis=1)).mean())
            else:
                env_data[rule]['lifetime_coverage_fraction'] = float(d['visited'].sum(axis=(1,2)).mean()/104)
            # Fixed non-overlapping episode bins; resample complete lifetimes.
            bins = 10
            edges = np.linspace(0,returns.shape[1],bins+1,dtype=int)
            curve = np.stack([returns[:,a:b].mean(axis=1) for a,b in zip(edges[:-1],edges[1:])],axis=1)
            samples = curve[rng.integers(0,len(curve),(10000,len(curve)))].mean(axis=1)
            lo,hi = np.quantile(samples,[.025,.975],axis=0)
            x = (edges[:-1]+edges[1:]+1)/2
            ax = axes[i,0]
            ax.plot(x,curve.mean(axis=0),label=LABELS[rule],color=COLORS[rule],linewidth=2)
            ax.fill_between(x,lo,hi,color=COLORS[rule],alpha=.13)
            ax.set(xlabel='Episode within fresh agent lifetime',ylabel='Extrinsic return per episode',
                   title='Random ABC' if name == 'random_abc' else 'Empty Rooms')
            ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
        results['environments'][name] = env_data
        ax = axes[i,1]
        for j,rule in enumerate(config['algorithms']):
            summary = env_data[rule]['lifetime_return']
            values = data[(name,rule)]['returns'].sum(axis=1)
            jitter = np.linspace(-.12,.12,len(values))
            ax.scatter(j+jitter,values,color=COLORS[rule],alpha=.5,s=24)
            low,high = summary['ci95']
            ax.errorbar(j,summary['mean'],yerr=[[summary['mean']-low],[high-summary['mean']]],fmt='o',
                        color=COLORS[rule],capsize=6,markersize=8,linewidth=2)
        ax.set(xticks=range(len(config['algorithms'])),
               xticklabels=[LABELS[r] for r in config['algorithms']],
               ylabel='Total extrinsic return per lifetime',title='Independent lifetime returns + mean 95% CI')
        ax.tick_params(axis='x',labelsize=9)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        for control in ['random','actor_critic']:
            a,b = data[(name,'disco')],data[(name,control)]
            for key in ['seed','task_index','values','goals']:
                np.testing.assert_array_equal(a[key],b[key])
            delta = a['returns'].sum(axis=1)-b['returns'].sum(axis=1)
            results['paired_comparisons'].append(dict(env=name,comparison=f'disco - {control}',
                  **interval(delta,rng),p_two_sided_sign_flip=paired_test(delta)))
    # Holm correction across all primary comparisons; CIs are marginal 95%.
    ordered = sorted(results['paired_comparisons'],key=lambda d:d['p_two_sided_sign_flip'])
    previous = 0.
    for rank,row in enumerate(ordered):
        previous = max(previous,min(1.,(len(ordered)-rank)*row['p_two_sided_sign_flip']))
        row['p_holm'] = previous
    axes[0,0].legend(frameon=False,fontsize=9)
    figure.suptitle('Disco103 transfer to 2020 gridworlds · full lifetimes · frozen update rule',fontsize=14)
    figure.savefig(directory/'learning_curves.png',dpi=180)
    plt.close(figure)
    save_json(directory/'summary.json',results)
    lines = ['# Earlier gridworld pilot','',
             'Small-agent, online-only integration check; not the full-architecture Disco baseline.','',
             '| Environment | Method | Lifetimes | Mean lifetime return |',
             '|---|---|---:|---:|']
    for name,methods in results['environments'].items():
        for rule,row in methods.items():
            r=row['lifetime_return']
            lines.append(f"| {name} | {rule} | {r['n']} | {r['mean']:.3f} |")
    lines += ['','Data, uncertainty and comparisons: `summary.json`. Settings: `manifest.json`.','',
              '![Curves](learning_curves.png)','']
    (directory/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(results,indent=2))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',default='results/pilot')
    args=parser.parse_args()
    analyze(args.directory)

if __name__=='__main__': main()
