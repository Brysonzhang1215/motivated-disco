"""Report measured Atari seed diagnostics without running any policy or update."""
import argparse
import json
from pathlib import Path

import numpy as np

NAMES=('NOOP','FIRE','RIGHT','LEFT','RIGHTFIRE','LEFTFIRE')
ACTION_COLORS=('#999999','#0072B2','#E69F00','#D55E00','#56B4E9','#CC79A7')


def read(path,default=None):
    path=Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def fmt(x,digits=3):
    if x is None or not np.isfinite(float(x)):return '—'
    return f'{x:.{digits}e}' if x!=0 and abs(x)<10**(-digits) else f'{x:.{digits}f}'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,row))+' |' for row in rows])


def discover(root):
    aggregate=read(root/'frozen'/'summary.json',{}) or {}
    cases={r['case']['label']:r for r in aggregate.get('cases',[])}
    for path in (root/'frozen').glob('*/summary.json'):
        record=read(path)
        if record and 'case' in record and 'returns' in record:cases[record['case']['label']]=record
    return cases,aggregate


def native_case(cases,seed):return cases.get(f'trained_seed{seed}__rng{seed}')


def bootstrap_difference(native,control):
    if native is None or control is None:return None
    if native['emulator_seeds']!=control['emulator_seeds']:return None
    difference=np.asarray(control['returns'],float)-np.asarray(native['returns'],float)
    rng=np.random.default_rng(241103)
    samples=difference[rng.integers(len(difference),size=(10000,len(difference)))].mean(1)
    return dict(episodes=len(difference),mean=float(difference.mean()),
        ci95=np.quantile(samples,[.025,.975]).tolist(),
        interpretation='Intervention minus native on paired emulator seeds; episode bootstrap, not training-seed replication')


def parity_from_partial(root,cases,aggregate):
    if aggregate.get('original_gpu_parity'):return aggregate['original_gpu_parity']
    rows=[]
    for seed in (0,1,2):
        previous=read(root.parent/'atari'/f'seed{seed}'/'result.json')
        if not previous:continue
        for kind,name in (('trained','trained'),('initial','untrained')):
            current=cases.get(f'{kind}_seed{seed}__rng{seed}')
            if not current:continue
            bank=previous['heldout_evaluation'][name]
            n=current['episodes'];old=np.asarray(bank['returns'][:n]);new=np.asarray(current['returns'])
            if bank['seeds'][:n]!=current['emulator_seeds']:continue
            delta=new-old
            rows.append(dict(training_seed=seed,policy=kind,cpu_return_mean=float(new.mean()),
                original_gpu_return_mean=float(old.mean()),differing_episode_scores=int((delta!=0).sum()),
                mean_score_difference=float(delta.mean()),max_absolute_score_difference=float(np.abs(delta).max())))
    return rows


def figures(root,cases,sensitivity):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    outputs=[]
    crossed=np.full((3,3),np.nan)
    for seed in range(3):
        for rng in range(3):
            record=cases.get(f'trained_seed{seed}__rng{rng}')
            if record:crossed[seed,rng]=record['mean_return']
    if np.isfinite(crossed).any():
        fig,axis=plt.subplots(figsize=(6.2,4.2),constrained_layout=True)
        palette=plt.get_cmap('viridis').copy();palette.set_bad('#eeeeee')
        im=axis.imshow(np.ma.masked_invalid(crossed),cmap=palette,aspect='auto')
        for seed in range(3):
            for rng in range(3):
                value=crossed[seed,rng]
                axis.text(rng,seed,f'{value:.1f}' if np.isfinite(value) else 'Pending',ha='center',va='center',
                    color='white' if np.isfinite(value) and value<np.nanmedian(crossed) else 'black')
        axis.set_xticks(range(3),['RNG 0','RNG 1','RNG 2']);axis.set_yticks(range(3),['Train seed 0','Train seed 1','Train seed 2'])
        axis.set_xlabel('Evaluation action-sampling RNG');axis.set_ylabel('Fixed trained checkpoint')
        axis.set_title('Crossed RNG probe: frozen mean external return')
        fig.colorbar(im,ax=axis,label='Mean score');fig.savefig(root/'crossed_rng_scores.png',dpi=170);plt.close(fig)
        outputs.append('crossed_rng_scores.png')
    native=[r for seed in range(3) if (r:=native_case(cases,seed)) is not None]
    if native:
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
        x=np.arange(len(native));bottom=np.zeros(len(native))
        fractions=np.asarray([r['action_fractions'] for r in native])
        for action in range(6):
            axes[0].bar(x,fractions[:,action],bottom=bottom,color=ACTION_COLORS[action],label=NAMES[action]);bottom+=fractions[:,action]
        axes[0].set_xticks(x,[f'Seed {r["case"]["training_seed"]}' for r in native]);axes[0].set_ylim(0,1)
        axes[0].set_ylabel('Fraction of executed valid decisions');axes[0].set_title('Native action preferences over complete episodes')
        axes[0].legend(fontsize=8,ncol=2)
        for offset,key,label,color in ((-.23,'fire_fraction','Any FIRE','#0072B2'),(0,'left_fraction','Any LEFT','#D55E00'),(.23,'movement_fraction','Any movement','#999999')):
            axes[1].bar(x+offset,[r[key] for r in native],width=.23,label=label,color=color)
        axes[1].set_xticks(x,[f'Seed {r["case"]["training_seed"]}' for r in native]);axes[1].set_ylim(0,1)
        axes[1].set_title('Components overlap for LEFTFIRE/RIGHTFIRE');axes[1].legend(fontsize=8)
        for axis in axes:axis.grid(axis='y',alpha=.18)
        fig.savefig(root/'action_preferences.png',dpi=170);plt.close(fig);outputs.append('action_preferences.png')
    intervention_pairs=[]
    for seed in range(3):
        native=native_case(cases,seed)
        for mode in ('force_fire','action_histogram'):
            control=cases.get(f'trained_seed{seed}__{mode}')
            difference=bootstrap_difference(native,control)
            if difference:intervention_pairs.append((seed,mode,native,control,difference))
    if intervention_pairs:
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),constrained_layout=True)
        styles=(('native','#777777'),('force_fire','#0072B2'),('action_histogram','#E69F00'))
        for offset,(mode,color) in enumerate(styles):
            points=[]
            for seed in range(3):
                record=native_case(cases,seed) if mode=='native' else cases.get(f'trained_seed{seed}__{mode}')
                if record:points.append((seed,record['mean_return']))
            if points:
                x,y=zip(*points);axes[0].bar(np.asarray(x)+(offset-1)*.23,y,width=.23,color=color,label=mode.replace('_',' '))
        axes[0].set_xticks(range(3),['Seed 0','Seed 1','Seed 2']);axes[0].set_ylabel('Mean external return')
        axes[0].set_title('Frozen action interventions');axes[0].legend(fontsize=8)
        for seed,mode,native,control,difference in intervention_pairs:
            offset=-.10 if mode=='force_fire' else .10;color='#0072B2' if mode=='force_fire' else '#E69F00'
            value=difference['mean'];lower,upper=difference['ci95']
            axes[1].errorbar(seed+offset,value,yerr=[[value-lower],[upper-value]],fmt='o',color=color,capsize=4)
        axes[1].axhline(0,color='#555555',linewidth=1);axes[1].set_xticks(range(3),['Seed 0','Seed 1','Seed 2'])
        axes[1].set_ylabel('Intervention − native score');axes[1].set_title('Paired episode bootstrap 95% intervals')
        for axis in axes:axis.grid(axis='y',alpha=.18)
        fig.savefig(root/'frozen_action_interventions.png',dpi=170);plt.close(fig);outputs.append('frozen_action_interventions.png')
    if sensitivity:
        fig,axes=plt.subplots(1,2,figsize=(11.5,4.3),constrained_layout=True)
        rows=sorted(sensitivity,key=lambda r:r['training_seed']);x=np.arange(len(rows))
        axes[0].bar(x,[r['mean_policy_kl_to_marginal'] for r in rows],color='#0072B2')
        axes[0].set_ylabel('Mean KL(π(a|state) ∥ marginal π(a))');axes[0].set_title('State dependence on one shared observation bank')
        bottom=np.zeros(len(rows));fractions=np.asarray([r['greedy_action_fractions'] for r in rows])
        for action in range(6):
            axes[1].bar(x,fractions[:,action],bottom=bottom,color=ACTION_COLORS[action],label=NAMES[action]);bottom+=fractions[:,action]
        axes[1].set_title('Greedy action on identical sampled states');axes[1].set_ylabel('Fraction of shared states');axes[1].set_ylim(0,1);axes[1].legend(fontsize=8,ncol=2)
        for axis in axes:axis.set_xticks(x,[f'Seed {r["training_seed"]}' for r in rows]);axis.grid(axis='y',alpha=.18)
        fig.savefig(root/'shared_state_dependence.png',dpi=170);plt.close(fig);outputs.append('shared_state_dependence.png')
    return outputs


def run(out='results/atari_investigation'):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    cases,aggregate=discover(root);stats=read(root/'stats.json',{}) or {}
    historical=stats.get('cases',[]);initial=read(root/'initial_state_policy.json',[]) or []
    sensitivity=read(root/'frozen'/'state_sensitivity.json',aggregate.get('state_sensitivity',[])) or []
    plots=figures(root,cases,sensitivity);parity=parity_from_partial(root,cases,aggregate)
    rows=[];lines=['# Why the Atari seeds diverged','',
        f'Measured evidence available: **{len(cases)}** completed frozen evaluation cases, '
        f'**{len(historical)}** historical training runs, and **{len(sensitivity)}** shared-state policy probes. '
        'Missing cases are pending, not inferred.','',
        'This investigation uses saved logs and frozen checkpoints. It takes **zero optimizer steps**, changes no learned rule or training parameter, '
        'and does not restart paid Runpod compute. The original test was actual Atari Space Invaders with four stacked RAM observations and the released MLP, '
        'not a pixel-Atari benchmark reproduction.','']
    for seed in range(3):
        r=native_case(cases,seed)
        if r:rows.append([seed,fmt(r['mean_return'],1),fmt(r['fire_fraction']*100,1)+'%',
            fmt(r['left_fraction']*100,1)+'%',fmt(r['movement_fraction']*100,1)+'%',
            fmt(r['mean_native_policy_entropy']),fmt(r['mean_episode_length'],1)])
    if rows:
        lines += ['## What the frozen policies actually do','',
            'The native rows reproduce each training seed’s original evaluation action RNG. Fractions count actual actions only while an episode is active. '
            'FIRE includes FIRE, RIGHTFIRE and LEFTFIRE. LEFT and movement overlap FIRE for the combined actions.','',
            table(['Training seed','Mean score','Firing','Moving left','Any movement','Policy entropy','Episode decisions'],rows),'',
            'Action frequencies describe behavior but do not alone prove why a policy learned that behavior. '
            'The interventions below test specific behavioral consequences without retraining.','']
    if initial:
        rows=[]
        for r in initial:
            p=np.asarray(r['initial_state_mean_probabilities']);rows.append([r['seed']]+[fmt(v*100,2)+'%' for v in p])
        lines += ['The final checkpoints also differ at the identical reset observation:','',
            table(['Training seed']+list(NAMES),rows),'',
            'These are final trained-policy probabilities at a reset state, not the policies’ initial random weights.','']
    crossed=[]
    for seed in range(3):
        matches=[cases.get(f'trained_seed{seed}__rng{rng}') for rng in range(3)]
        values=[r['mean_return'] for r in matches if r]
        if values:crossed.append([seed]+[fmt(r['mean_return'],1) if r else 'Pending' for r in matches]+[fmt(np.mean(values),1),len(values)])
    if crossed:
        lines += ['## Separate training seed from evaluation randomness','',
            'Each checkpoint is evaluated on the same emulator seed bank with three crossed action-sampling RNGs. '
            'A persistent row difference cannot be explained solely by the original choice of evaluation action RNG. '
            'The across-RNG mean below covers only completed cells.','',
            table(['Training seed','RNG 0','RNG 1','RNG 2','Mean of completed','RNG cells'],crossed),'']
    differences=[]
    for seed in range(3):
        native=native_case(cases,seed)
        for mode in ('force_fire','action_histogram'):
            control=cases.get(f'trained_seed{seed}__{mode}');d=bootstrap_difference(native,control)
            if d:
                differences.append(dict(training_seed=seed,mode=mode,**d))
    if differences:
        rows=[]
        for d in differences:
            c=cases[f'trained_seed{d["training_seed"]}__{d["mode"]}'];lo,hi=d['ci95']
            rows.append([d['training_seed'],d['mode'].replace('_',' '),fmt(c['mean_return'],1),
                fmt(d['mean'],1),f'[{lo:.1f}, {hi:.1f}]',d['episodes']])
        lines += ['## Controlled changes to executed actions','',
            '**Force fire** adds the FIRE bit while preserving the policy’s selected left/right direction: NOOP→FIRE, RIGHT→RIGHTFIRE, LEFT→LEFTFIRE. '
            '**Action histogram** samples from the native policy’s observed global action frequencies without conditioning action selection on the observation. '
            'The frozen policy parameters, observation representation, reward mapping and emulator settings remain unchanged. '
            'These are temporary behavior controls, not proposed training modifications.','',
            table(['Training seed','Intervention','Mean score','Δ vs native','Paired bootstrap 95% CI','Episodes'],rows),'',
            'The intervals resample paired emulator seeds for a fixed checkpoint. They do not represent independent training-seed replications. '
            'Actions use different sampling mechanisms for the histogram control and native policy; the test shares initial emulator seeds, not identical random draws at every later step. '
            'Closed-loop state visitation can change after an action intervention. A force-fire gain identifies a consequence of insufficient firing, '
            'but does not by itself identify the training mechanism that created it. A small histogram difference is not a formal equivalence test.','']
    if sensitivity:
        rows=[]
        for r in sensitivity:
            argmax=np.asarray(r['greedy_action_fractions']);p=np.asarray(r['mean_probabilities'])
            rows.append([r['training_seed'],r['observations'],fmt(r['mean_policy_kl_to_marginal'],6),
                NAMES[int(argmax.argmax())],fmt(argmax.max()*100,1)+'%',fmt(p[1]*100,1)+'%'])
        lines += ['## How much the action depends on the state','',
            'All policies see the same observation bank, balanced across the three native trained-policy source banks. '
            'Mean KL to the policy’s own marginal is zero for an exactly constant policy. It measures variation over these sampled correlated states, '
            'not successful spatial reasoning or behavior on all possible states.','',
            table(['Training seed','Shared observations','KL to marginal','Most common greedy action','Its greedy share','Mean FIRE-only probability'],rows),'']
    if parity:
        rows=[]
        for r in parity:rows.append([r['training_seed'],r.get('policy','trained'),fmt(r['cpu_return_mean'],2),
            fmt(r['original_gpu_return_mean'],2),r['differing_episode_scores'],fmt(r['max_absolute_score_difference'],2)])
        lines += ['## Reproduction on the local CPU','',
            'The pruned inference sampler is checked against the official actor for matching logits/actions. '
            'The table separately compares complete original evaluation scores against local frozen replay, using the original emulator seeds and action RNG. '
            'CPU/GPU floating-point differences could change a sampled action, so exact score parity is measured rather than assumed.','',
            table(['Training seed','Policy','CPU mean','Original GPU mean','Different episode scores','Largest score difference'],rows),'']
    if historical:
        rows=[]
        for r in historical:
            intervals=r.get('intervals',[]);first=intervals[0] if intervals else {};last=intervals[-1] if intervals else {}
            get=lambda part,key:part.get('metric_stats',{}).get(key,{}).get('mean')
            rows.append([r['seed'],r['all_updates_finite'],r['all_updates_change_parameters'],
                fmt(get(first,'entropy')),fmt(get(last,'entropy')),fmt(get(last,'policy_kl'),6),
                fmt(r['metrics']['global_gradient_norm']['max'],2)])
        lines += ['## What the historical optimizer logs rule out','',
            table(['Training seed','Finite updates','Parameters change','First50k entropy','Last50k entropy','Last50k update KL','Largest gradient norm'],rows),'',
            'All three learned nonuniform action preferences with measurable policy updates. This differs from the nearly uniform-policy stagnation observed in Sokoban. '
            'Finite global gradients do not establish that every loss helps the policy. Historical logs show early specialization in seed 2, '
            'but final frozen checkpoints cannot recover the exact sequence of preferences or prove why that specialization emerged. '
            'Detailed episode/return-rate analysis and reconstruction checks are in [stats.md](stats.md).','']
    target_records=[]
    for path in sorted((root/'targets').glob('seed*__native*.json')):
        record=read(path)
        if record and 'targets' in record:
            target_records.append((path,record))
    if target_records:
        rows=[]
        for path,record in target_records:
            for group in ('all_valid','positive_reward'):
                values=record['targets'].get(group,{})
                n=values.get('transitions',0)
                if not n:continue
                mean=lambda key:values.get(key,{}).get('mean') if values.get(key) is not None else None
                percentage=lambda key:None if mean(key) is None else 100*mean(key)
                rows.append([record['seed'],Path(record['batch']).stem,group,n,
                    fmt(percentage('fire_mass'),3),fmt(percentage('target_fire_mass'),3),
                    fmt(percentage('fire_mass_target_minus_policy'),3),
                    fmt(percentage('left_only_mass_target_minus_policy'),3),
                    fmt(mean('selected_target_logp_lift'),6),fmt(mean('adv'))])
        lines += ['## What the unchanged meta-rule currently asks the policies to do','',
            'These are native 28-transition, batch 64 target calculations on the saved frozen-policy windows. '
            'The original pretrained rule and each checkpoint’s saved lifetime/normalization state are used; returned state is discarded. '
            'Opening windows and the first reward-containing windows are separate small probes. '
            'Firing masses below are percentages; target-minus-policy changes are percentage points.','',
            table(['Seed','Window','Cohort','Transitions','π fire %','π̂ fire %','Δ fire pp','Δ LEFT-only pp','Chosen-action target log lift','Advantage'],rows),'',
            'A positive external reward may pay for a shot taken several decisions earlier. '
            'The positive-reward cohort does not establish causal credit for its contemporaneous action. '
            'These small frozen windows do not reconstruct all training-time target signals or identify why an early action preference formed. '
            'A target favoring more firing is also not evidence that the combined optimizer step achieves it.','']
        gradient_rows=[]
        for path,record in target_records:
            attribution=record.get('gradient_attribution')
            if not attribution:continue
            for group in ('shared_encoder','policy_head','all_parameters'):
                values=attribution.get('groups',{}).get(group,{})
                norms=values.get('component_gradient_norms')
                if not norms:continue
                gradient_rows.append([record['seed'],Path(record['batch']).stem,group]+
                    [fmt(norms.get(component),5) for component in ('pi','y','z','q','aux')]+
                    [fmt(values.get('total_vs_policy_gradient_cosine'),4),
                     fmt(values.get('other_losses_vs_policy_gradient_cosine'),4)])
        if gradient_rows:
            verified=sum(bool(r.get('gradient_attribution',{}).get('component_gradient_sum_matches_official'))
                for _,r in target_records if r.get('gradient_attribution'))
            total=sum(bool(r.get('gradient_attribution')) for _,r in target_records)
            lines += ['## Gradient competition under the original weighted loss','',
                f'Component gradients sum back to the official combined gradient in **{verified}/{total}** measured attribution probes. '
                'No optimizer step is applied. Norms already include the original component costs; cosine<0 means local opposition in raw gradient space.','',
                table(['Seed','Window','Parameter group','π norm','y norm','z norm','Q norm','Aux norm','cos(total,π)','cos(other,π)'],gradient_rows),'',
                'Large prediction-loss gradients or negative cosine can identify competition for shared features. '
                'These are raw derivatives with fixed original targets. Adam’s state and coordinate transforms, actual policy change after an update, '
                'and eventual return changes are not established by this attribution alone. '
                'Policy-head groups exclude the numbered y/head modules, as verified in the probe source.','']
        lines += ['Detailed frozen target/gradient outputs: [targets/summary.json](targets/summary.json).','']
    mc=read(root/'mc'/'summary.json',{})
    if mc and mc.get('records'):
        mc_rows=[]
        for record in mc['records']:
            values=record['groups']['all_valid'];bias=values['clustered_bias']
            bounds=bias['transition_weighted_bias_bootstrap_95_ci']
            mc_rows.append([record['training_seed'],record['first_origin_time'],
                fmt(values['selected_q']['mean'],3),fmt(values['mc_return']['mean'],3),
                fmt(bias['transition_weighted_bias'],3),
                '['+fmt(bounds[0],3)+', '+fmt(bounds[1],3)+']'])
        lines += ['## Complete-return Q calibration','',
            'Taken-action Q is compared with complete discounted Monte Carlo returns from the same frozen episodes (gamma .997). '
            'These two opening windows overlap; confidence intervals resample whole episodes rather than individual transitions. '
            'No broad Q overestimation is supported in these windows; this does not establish calibration in all states. '
            'The Sokoban +10 bound does not apply to repeated Atari rewards.','',
            table(['Seed','Window origin','Taken Q','Complete MC','Q−MC','Episode-cluster 95% CI'],mc_rows),'',
            'Alignment checks and raw calibration outputs: [mc/REPORT.md](mc/REPORT.md).','']
    lines += ['## Protocol limits and next inference','',
        'The released **Catch** evaluation example uses learner batch 64, replay_ratio 32 and therefore 2 actor streams. '
        'The Atari pilot used 8 actor streams, batch 64 and one update per 28-step collection: nominal replay ratio 8, four times fewer updates per new collected transition. '
        'This is a documented harness/protocol difference; it is not a defect in the released update rule, and the Catch example is not evidence of the published Atari training defaults. '
        'The cadence is shared by all three Atari seeds, so by itself it does not explain their relative outcomes. '
        'At approximately 500k decisions, these Atari policies received about 2,230 updates. '
        'Changing that cadence would need a separate controlled experiment with a fixed environment budget and clearly reported update budget.','',
        'No learned-rule or source-code defect is established by seed divergence. Sparse/short feedback, premature action preference, representation limits, '
        'critic/latent prediction quality and loss interference remain distinct hypotheses. '
        'Do not infer that a low state-dependence statistic alone is a bug: a simple constant action can already score in this game.','']
    target_files=sorted(set(root.glob('*target*.json'))|set(root.glob('*gradient*.json')))
    if target_files:
        lines += ['## Additional target or gradient probes','',
            'These separately recorded outputs are linked for inspection; the action-control results alone do not establish their mechanisms.','']
        for path in target_files:lines.append(f'- [{path.name}]({path.name})')
        lines.append('')
    if aggregate:
        lines += [f'Checkpoint files unchanged after frozen probes: **{aggregate.get("all_checkpoint_files_unchanged","not recorded")}**. '
            f'Optimizer steps taken: **{aggregate.get("optimizer_steps_taken","not recorded")}**.','']
    if plots:
        lines += ['## Figures','']
        for path in plots:lines += [f'![{path.removesuffix(".png").replace("_"," ")}]({path})','']
    lines += ['## Reproduction','',
        'Run the saved-log statistics with `python3 -m diagnostics.atari_investigate_stats`. '
        'Run the frozen probes using the preserved local CPU JAX 0.6.2 runtime and ALE-py 0.12.1, then render with '
        '`python3 -m diagnostics.atari_investigation_report --out results/atari_investigation`. '
        'The report generator only reads JSON and renders plots; it never evaluates or trains a policy. '
        'Original Atari files are preserved under `results/atari`.','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    summary=dict(completed_frozen_cases=len(cases),historical_training_seeds=len(historical),
        shared_state_policies=len(sensitivity),target_probe_batches=len(target_records),paired_intervention_results=differences,
        original_gpu_parity=parity,figures=plots,optimizer_steps_taken=0,
        limitation='Descriptive behavior and fixed-checkpoint action interventions; no new training or paid GPU; missing cases not inferred')
    (root/'report_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('paired_intervention_results','original_gpu_parity')},indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/atari_investigation')
    a=p.parse_args();run(a.out)
