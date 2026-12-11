"""Compare early-stop and control trials; aggregate counts before taking ratios."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def episodes(history):
    return sum(row['episodes'] for row in history)


def successes(history):
    return sum(row['successful_episodes'] for row in history)


def collect(root, seed):
    evaluation = read(root/'evaluation'/f'seed{seed}.json')
    histories = {}
    for name, source in evaluation['sources'].items():
        result = read(Path(source['folder'])/'result.json')
        histories[name] = result['history']
        assert result['completed'] and result['config']['seed'] == seed
        assert result['config']['weights_sha256'] == 'dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
        assert all(row['metrics']['finite'] == 1 for row in result['history'][1:])
    assert histories['control'][0]['evaluation'] == histories['early'][0]['evaluation']
    for row in histories['early']:
        assert row['episodes'] == row['early_deadlocks'] + row['timeouts'] + row['successful_episodes']
    return evaluation, histories


def run(root):
    evaluations, histories = zip(*(collect(root,seed) for seed in range(3)))
    summary = {}
    for arm in ('early','control'):
        runs = [h[arm] for h in histories]
        rows = [row for run in runs for row in run[1:]]
        summary[arm] = dict(episodes=sum(map(episodes,runs)), successes=sum(map(successes,runs)),
                            steps=sum(h[-1]['steps'] for h in runs),updates=sum(h[-1]['updates'] for h in runs))
        if arm=='early':
            summary[arm]['early_deadlocks'] = sum(r['early_deadlocks'] for r in rows)
            summary[arm]['timeouts'] = sum(r['timeouts'] for r in rows)
        exposures = [r['metrics']['success_terminal_count'] for r in rows]
        summary[arm]['replay_success_exposures'] = int(sum(exposures))
        for field in ('success_target_logp_delta','success_logp_delta'):
            summary[arm][field] = float(np.average([r['metrics'][field] for r in rows],weights=exposures))
        intervals = np.concatenate([np.diff([row['updates'] for row in h]) for h in runs])
        for field in ('entropy','pi_hat_entropy','policy_kl','pi_loss','y_loss','z_loss','global_gradient_norm','actual_parameter_delta_norm'):
            summary[arm][field] = float(np.average([r['metrics'][field] for r in rows],weights=intervals))
    score = lambda e,arm,task='fixed': e['cohorts'][task]['models'][arm]['solved']
    choices = [read(root/'choices'/f'seed{s}.json') for s in range(3)]
    for e in evaluations:
        assert e['sources']['control']['updates'] == 870, 'Inspect matched-update checkpoint before interpreting it'
    hazard = {m:float(np.mean([row['probability_of_irrecoverable_action'][m] for row in choices]))
              for m in ('initial','control','early')}
    fixed = {m:sum(score(ev,m) for ev in evaluations) for m in ('initial','control','early','early870')}
    other = {m:sum(score(ev,m,'held_out') for ev in evaluations) for m in fixed}
    gate = all(score(e,'early')>max(score(e,'initial'),score(e,'control')) for e in evaluations) and fixed['early870']>fixed['control']
    summary.update(fixed_solves=fixed,held_out_solves=other,extend_to_200k=gate,
                   mean_fatal_push_probability=hazard)
    (root/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')

    fig,axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    for arm,label,color in [('control','120-step control','#446a99'),('early','Early deadlock terminal','#bd5729')]:
        runs = [h[arm] for h in histories]
        budgets = np.array([0,10,25,50])
        rates = np.array([[row['evaluation']['success_rate']*100 for row in h] for h in runs])
        counts=np.array([np.cumsum([row['successful_episodes'] for row in h]) for h in runs])
        for ax, values in zip(axes,(rates,counts)):
            ax.plot(budgets,values.mean(axis=0),'.-',label=label,color=color)
            ax.fill_between(budgets, values.min(axis=0), values.max(axis=0),alpha=.12,color=color)
            ax.set_xticks(budgets)
            ax.set_xlabel('Training steps (thousands)')
            ax.grid(alpha=.2)
    axes[0].set_ylabel('Original fixed puzzle solved (%)')
    axes[1].set_ylabel('Training solves (cumulative)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Seed means and ranges during training')
    fig.savefig(root/'curves.png',dpi=160)
    plt.close(fig)
    c,a = summary['control'],summary['early']
    count_ratio = a['successes']/c['successes']
    fixed_n=sum(e['cohorts']['fixed']['models']['early']['episodes'] for e in evaluations)
    held_n=sum(e['cohorts']['held_out']['models']['early']['episodes'] for e in evaluations)
    mean_success = lambda arm: 100*fixed[arm]/fixed_n
    lines = ['# Early termination on proven two-box deadlocks','',
             f"The early-stop policies solved {fixed['early']}/{fixed_n} ({mean_success('early'):.1f}%) on the original fixed puzzle. The paired control solved {fixed['control']}/{fixed_n} ({mean_success('control'):.1f}%), and the initial policies solved {fixed['initial']}/{fixed_n} ({mean_success('initial'):.1f}%). Training yielded {a['successes']} wins with early stopping and {c['successes']} with the control ({count_ratio:.2f}×).",'',
             '## Original-environment evaluation','',
             'Each cell counts solves out of 1,024 episodes on the same fixed puzzle and paired action-sampling RNG. The three rows use independent training seeds. The early-stop column uses the final 50k-step checkpoint. Development evaluations used different RNG.', '',
             '| Seed | Initial | 120-step control | Early stop | Early stop at 870 updates | Paired gains / losses vs control at 50k |',
             '|---|---:|---:|---:|---:|---:|']
    for e in evaluations:
        diff=e['cohorts']['fixed']['contrasts']['control_to_early']
        lines.append(f"| {e['seed']} | {score(e,'initial')} | {score(e,'control')} | {score(e,'early')} | {score(e,'early870')} | {diff['gained']} / {diff['lost']} |")
    greedy = {arm:[e['cohorts']['fixed']['models'][arm]['greedy'] for e in evaluations] for arm in ('early','control')}
    lines += ['',f"Greedy fixed-board success by seed was {greedy['early']} for early stopping and {greedy['control']} for the control. The original evaluation records +10 per solve. On the 128 held-out layouts, four stochastic repeats per layout and three seeds gave {other['early']}/{held_n} solves with early stopping, {other['control']}/{held_n} with the control and {other['initial']}/{held_n} at initialization.",'',
              '![Training and evaluation curves](curves.png)','',
              '## Did the policies learn to avoid the fatal move?','',
              f"In {choices[0]['decisions']:,} previously recorded at-risk decisions ({choices[0]['unique_histories']} distinct four-frame observations), every policy saw exactly the same states. Each still allowed a solution within the remaining time and had at least one move that made it permanently impossible. The mean probability assigned to such a move was {100*hazard['initial']:.2f}% before training, {100*hazard['control']:.2f}% after control training and {100*hazard['early']:.2f}% after early-stop training. Uniform action sampling would give {100*choices[0]['uniform']:.2f}%. These histories came from the untrained seed-0 policy. This is a comparison of action choice conditional on a common set of positions.",'',
              '## Interaction and optimization','',
              '| Seed | Control physical steps / updates | Early physical steps / updates | Early deadlocks | Timeouts | Training solves, control → early |',
              '|---|---:|---:|---:|---:|---:|']
    for i,h in enumerate(histories):
        last_c,last_a=h['control'][-1],h['early'][-1]
        lines.append(f"| {i} | {last_c['steps']} / {last_c['updates']} | {last_a['steps']} / {last_a['updates']} | {sum(r['early_deadlocks'] for r in h['early'])} | {sum(r['timeouts'] for r in h['early'])} | {successes(h['control'])} → {successes(h['early'])} |")
    lines += ['',f"The control completed {c['episodes']} training episodes. The variant completed {a['episodes']}, including {a['early_deadlocks']} early failures and {a['timeouts']} natural timeouts. Extra reset transitions account for the small update-count difference at the same physical-step budget. The separate 870-update checkpoints isolate that difference. Replayed solving transitions totaled {c['replay_success_exposures']:,} in the control and {a['replay_success_exposures']:,} in the variant.",'',
              '| Metric | Control | Early stop |','|---|---:|---:|']
    labels = {'success_target_logp_delta':'Solving-action target log-probability lift',
              'success_logp_delta':'Solving-action log-probability change after update',
              'entropy':'Policy entropy','pi_hat_entropy':'Target entropy','policy_kl':'Policy KL before to after',
              'pi_loss':'Policy loss','y_loss':'Prediction loss y','z_loss':'Prediction loss z',
              'global_gradient_norm':'Gradient norm','actual_parameter_delta_norm':'Parameter update norm'}
    lines += [f"| {name} | {c[field]:.6g} | {a[field]:.6g} |" for field,name in labels.items()]
    lines += ['', 'The two solving-action metrics weight each interval by its replayed solving transitions. The other means weight intervals by optimizer updates. Full training histories include interval returns, corner deadlocks and terminal box counts. Evaluation JSONs include maximum boxes placed and the fraction of fixed-puzzle steps spent in irrecoverable states.', '',
              '## Protocol and reproducibility','',
              'At the first move into an irrecoverable state the trial emits a normal zero-reward LAST with discount zero, immediately followed by the established nonphysical reset on the next call. The exact test uses the fixed-board reachability graph; all 6,875 reachable state labels agree with an independent geometric criterion on this puzzle (a box against the outer wall). Every evaluation used the original adapter, including its 120-step time limit. Tests verified the terminal observation, reward alignment, physical step count, solve, timeout and reset behavior.', '',
              'Both conditions ran locally on the same CPU backend after Runpod declined placement. Native random initialization, frozen Disco103 weights, MLP architecture, LR 3e-4, external rewards and uniform replay were identical. No donor policy was used. The development curves use 128 sampled episodes per seed per point. Repetition reduces action-sampling noise on one fixed layout. Generalization evidence comes from the separate held-out layouts.', '',
              'The predefined extension screen '+('passed.' if gate else 'did not pass. The study stopped at 50k steps per seed and condition.'),'',
              'From the project root, use the experiment Python.','',
              '```sh','python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 50000 --seeds 0 1 2 --out results/sokoban_early_stop/control',
              'python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --early-deadlock --steps 50000 --seeds 0 1 2 --out results/sokoban_early_stop/early',
              'for seed in 0 1 2; do', '  python -m diagnostics.local_sokoban diagnostics.sokoban_early_eval --seed "$seed"', '  python -m diagnostics.local_sokoban diagnostics.sokoban_deadlock_choices --seed "$seed"', 'done','python -m diagnostics.sokoban_early_report','```','',
              '[Predeclared protocol](PROTOCOL.md) · [Numeric comparison](comparison.json) · [Independent evaluation](evaluation/) · [Transition tests](tests.log)','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('results/sokoban_early_stop'))
    run(parser.parse_args().root)
