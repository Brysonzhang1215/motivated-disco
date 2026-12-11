"""Render executed whole-solution credit results; no inference or optimization."""
import json
from pathlib import Path
import numpy as np


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,r))+' |' for r in rows])


def run(root='results/sokoban_credit'):
    root=Path(root);reports=json.loads((root/'summary.json').read_text())
    updates=json.loads((root/'updates/summary.json').read_text())
    native=[r for r in reports if r['case'].startswith('fixed_original50k')]
    trained=[r for r in reports if 'initial' not in r['case']]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#0072B2','#D55E00','#009E73']
    fig,axes=plt.subplots(1,2,figsize=(12,4.1),constrained_layout=True)
    metrics=['retained_setup_mean_target_log_lift','final_push_target_log_lift']
    for ax,key,title in zip(axes,metrics,['Productive setup actions after removing state loops','Final solving push']):
        for seed,r in enumerate(native):
            m=r['metrics'][key];lo,hi=m['native_batch_cluster_bootstrap_95_ci']
            ax.errorbar(seed,m['mean'],yerr=[[m['mean']-lo],[hi-m['mean']]],fmt='o',color=colors[seed],capsize=4)
        ax.axhline(0,color='#555555',linewidth=1);ax.set_xticks(range(3),['Seed 0','Seed 1','Seed 2'])
        ax.set_ylabel('Mean log π̂(taken action) − log π(taken action)');ax.set_title(title,fontsize=10);ax.grid(alpha=.2)
    fig.suptitle('Native-cadence 50k checkpoints: credit on actual successful solutions')
    fig.savefig(root/'setup_and_final_credit.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),constrained_layout=True)
    for seed,r in enumerate(native):
        steps=json.loads((root/r['case']/'successful_steps.json').read_text())
        x=[];y=[]
        for distance in range(16):
            v=[s['target_logp_lift'] for s in steps if s['steps_before_solve']==distance and s['retained_after_loop_erasure']]
            if v:x.append(distance);y.append(np.mean(v))
        axes[0].plot(x,y,'o-',markersize=3,color=colors[seed],label=f'Seed {seed}')
    axes[0].axhline(0,color='#555555',linewidth=1);axes[0].invert_xaxis();axes[0].grid(alpha=.2)
    axes[0].set_xlabel('Actions remaining before solving push (0 = final push)')
    axes[0].set_ylabel('Mean target log-probability lift');axes[0].legend(fontsize=9)
    axes[0].set_title('Retained actions in successful recorded paths',fontsize=10)
    sample=next(r for r in updates if r['seed']==1)
    example=next(e for e in sample['episodes'] if e['length']==5)
    idx=np.arange(5);labels=['Right\nfirst box','Down\nsetup','Left\nsetup','Down\nsetup','Right\nsolve']
    axes[1].bar(idx-.18,example['per_step_target_logp_lift'],width=.36,label='Generated target')
    axes[1].bar(idx+.18,example['per_step_actual_logp_delta'],width=.36,label='After one full update')
    axes[1].axhline(0,color='#555555',linewidth=1);axes[1].set_xticks(idx,labels,fontsize=9)
    axes[1].set_ylabel('Taken-action log-probability change');axes[1].legend(fontsize=8)
    axes[1].set_title('Actual five-step success, seed 1 (one conditional probe)',fontsize=10)
    fig.savefig(root/'path_credit_and_update.png',dpi=160);plt.close(fig)
    lines=['# Whole-solution credit investigation','',
        '**The hypothesis that weak final-push credit is compensated by strong earlier setup credit is not supported in the trained checkpoints tested.** '
        'Some earlier actions receive positive target lift, but average productive setup credit and complete-path target lift remain negative. '
        'Actual parameter updates are more mixed because the original optimizer combines several losses and momentum.','',
        f'The analysis reuses **{sum(r["episodes"] for r in reports):,} complete first episodes** at 12 frozen checkpoint cases, '
        f'including **{sum(r["successful_episodes"] for r in reports)} successful solutions**. '
        f'Nine trained cases contain **{sum(r["successful_episodes"] for r in trained)} successes**; the other three cases are seeded initial policies. '
        'These are three training seeds, not twelve independent training replications.','',
        '## Productive setup moves versus the final push','',
        'Rows below use the native two-actor, one-collection-per-update checkpoints at 50k steps. '
        'Setup means are calculated per successful episode after erasing repeated physical-state loops, then averaged across episodes. '
        'Loop erasure labels a subset of the actual recorded actions; it does not assert that these form an optimal solution or that changing history would leave policy outputs unchanged. '
        'Positive log lift strengthens the recorded action target; negative lift weakens it.','']
    rows=[]
    for r in native:
        m=r['metrics'];rows.append([r['case'].split('seed')[-1],r['successful_episodes'],
            f"{m['retained_setup_mean_target_log_lift']['mean']:.6f}",
            f"{m['final_push_target_log_lift']['mean']:.6f}",
            f"{m['whole_path_target_log_lift']['mean']:.6f}",
            f"{100*m['loop_erased_path_target_log_lift']['fraction_positive']:.1f}%"])
    lines += [table(['Seed','Successes','Setup mean lift','Final push lift','Whole-path sum lift','Positive loop-erased path sums'],rows),'',
        'All nine trained checkpoint cases have negative mean setup lift and negative mean loop-erased path-sum lift. '
        'The three 200k checkpoint cases used the previously reported four-collections-per-update cadence; they are not native-cadence 200k results. '
        'The individual sequence, role and probability records are saved in each case directory.','',
        '## Example: a complete five-action success','',
        'This is a naturally sampled successful episode from seed 1, not a forced training demonstration. '
        'The batch containing it is unchanged and has two successful first episodes among its 64 streams.','']
    rows=[]
    names=['Right: place first box','Down: setup','Left: setup','Down: setup','Right: solve']
    for i,name in enumerate(names):rows.append([i+1,name,f"{example['per_step_target_logp_lift'][i]:.6f}",
        f"{example['per_step_actual_logp_delta'][i]:.6f}"])
    lines += [table(['Move','Role','Target log lift','Actual full-update log change'],rows),'',
        'In this episode all five generated taken-action target lifts are negative, despite correct terminal reward +10. '
        'The full update still increases some action probabilities. Target lift and actual update direction therefore must be measured separately.','',
        '## Disposable update tests','',
        'One official update was applied to a discarded copy of each original-cadence learner using its saved native 28×64 actor batch. '
        'Rewards, actions, behavior logits, optimizer state and learned rule were preserved. No updated policy or meta-state was persisted. '
        'All reconstructed valid pre-terminal observations exactly match the saved frames. Actor/learner compilation differences in stored logits are checked within measured float32 precision.','']
    rows=[]
    for r in updates:
        c=r['canonical_exact_five_action_sequence'];eps=r['episodes']
        rows.append([r['seed'],r['rewarded_transition_count'],len(eps),
            f"{np.mean([e['whole_path_actual_logp_delta'] for e in eps]):.6f}",
            f"{np.mean([e['retained_path_actual_logp_delta_sum'] for e in eps]):.6f}",
            f"{100*np.expm1(c['logp_delta']):.4f}%"])
    lines += [table(['Seed','Rewarded batch transitions','Successful first episodes','Whole actual-path Δlogp','Retained-step sum Δlogp','Exact five-action solution probability relative change'],rows),'',
        'All four sampled successful episodes have a positive whole-recorded-path log-probability change after their batch update. '
        'For seeds 0 and 2, however, the retained productive-step sum decreases: favorable changes to extra walks/blocked actions can hide weaker credit to the useful path. '
        'The diagnostic exact five-action solution becomes less likely in seeds 0 and 2 and slightly more likely in seed 1. '
        'That solution is only evaluated; it is never inserted as training data. These three conditional one-step probes do not demonstrate changes in overall evaluation success.','',
        '## Outcome matching and limitations','',
        'Decisions were also grouped by identical four-frame observation, elapsed episode time and action. '
        'Within the native 50k cases, success-conditioned target lift minus failure-conditioned lift averages '
        +'/'.join(f"{r['matched_success_failure']['success_exposure_weighted_lift_difference']:.6f}" for r in native)
        +' across seeds 0/1/2. This provides no consistent hidden positive setup-credit signal. '
        'These descriptions condition on eventual success; future and batch context differ, so they do not establish causal action values.','',
        'Path target log sums are not probabilities under a single deployable target policy: π̂ can depend on future observations, rewards and batch context. '
        'Mean path sums also favor shorter paths, which is why per-step means, loop-erased subsets and a fixed five-action sequence are reported separately. '
        'Bootstrap outputs resample whole episodes and, additionally, the eight native batch groups to acknowledge shared target-generation context. '
        'Neither replaces replication across training seeds. Only final frozen checkpoints are tested; exact historical target evolution cannot be recovered from scalar logs.','',
        'No confirmed learned-rule defect is established. The result isolates weak useful path credit at these checkpoints; value/prediction inputs, normalization/lifetime state, competing losses and optimizer history remain possible causes. '
        'The single recommended next experiment is a frozen-batch probe that changes only the advantage-normalization state (adv_ema_state), comparing saved and freshly initialized states on these identical successful paths. '
        'Keep learned parameters, target-network parameters, TD-normalization state and lifetime RNN state fixed, and discard returned state. This has not been run and would diagnose sensitivity, not establish a training fix.','',
        '## Reproduction and preservation','',
        'Run these commands from the repository root in the existing experiment environment (Python 3.12.3, JAX 0.6.2). '
        'The trace and report need NumPy and matplotlib; the disposable update probe also needs the original DiscoRL dependencies and saved learner files.','',
        '```sh\npython -m diagnostics.sokoban_credit_trace\nJAX_PLATFORMS=cpu python -m diagnostics.sokoban_credit_update\npython -m pytest -q diagnostics/test_sokoban_credit.py\npython -m diagnostics.sokoban_credit_report\n```','',
        'This investigation ran locally on CPU, with three discarded optimizer steps and zero persisted training updates. '
        'The original policies and pretrained weights retain their recorded hashes. See verification.json for counts, provenance and source hashes.','',
        'Artifacts: [all case statistics](summary.json), [discarded-update results](updates/summary.json), '
        '[trace source](../../diagnostics/sokoban_credit_trace.py), [update-probe source](../../diagnostics/sokoban_credit_update.py).','',
        '![Setup and final credit](setup_and_final_credit.png)','',
        '![Credit along the path and actual update](path_credit_and_update.png)','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    print('CREDIT_REPORT',len(reports),'cases',sum(r['successful_episodes'] for r in reports),'successful episodes',len(updates),'discarded updates')


if __name__=='__main__':run()
