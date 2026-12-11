"""Report executed ALE RAM diagnostic runs without launching training.

JSON-only reader. Development history and explicitly recorded held-out tests
are kept distinct. Missing seeds, metrics or evaluations remain unmeasured.
"""
import argparse
import json
from pathlib import Path

import numpy as np

COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7')


def read(path):
    return json.loads(Path(path).read_text())


def fmt(value, digits=2):
    if value is None:
        return '—'
    try:
        return f'{float(value):.{digits}f}' if np.isfinite(float(value)) else '—'
    except (TypeError, ValueError):
        return '—'


def evaluation(value):
    """Accept direct evaluation records and explicit {evaluation:...} wrappers."""
    if not isinstance(value, dict):return {}
    return value.get('evaluation', value)


def avg(value):
    value=evaluation(value)
    if value.get('mean_return') is not None:return float(value['mean_return'])
    returns=value.get('returns', [])
    return float(np.mean(returns)) if len(returns) else None


def n_eval(value):
    value=evaluation(value)
    returns=value.get('returns', [])
    return len(returns) if len(returns) else value.get('episodes', value.get('n_episodes'))


def seed(record, folder):
    return record.get('config', {}).get('seed', folder.name)


def discover(root):
    records=[]
    parents={path.parent for name in ('progress.json','result.json') for path in root.rglob(name)}
    for folder in sorted(parents):
        progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {}
        result=read(folder/'result.json') if (folder/'result.json').exists() else {}
        record={**progress, **result}
        if not isinstance(record.get('history'),list) or not record.get('config'):continue
        if not record['history']:continue
        record['_folder']=str(folder);record['_seed']=seed(record,folder)
        records.append(record)
    return sorted(records,key=lambda r:str(r['_seed']))


def heldout_bank(record):
    # A development history entry is never silently relabeled as a test result.
    for key in ('final_evaluation','test_evaluation','heldout_evaluation','evaluation_heldout'):
        if isinstance(record.get(key),dict):
            value=record[key]
            if 'trained' in value:
                return {name:evaluation(item) for name,item in value.items() if isinstance(item,dict)}
            return {'trained':evaluation(value)}
    return {}


def heldout(record):
    return heldout_bank(record).get('trained',{})


def confidence_interval(comparison):
    interval=comparison.get('paired_bootstrap_95_ci') if isinstance(comparison,dict) else None
    if not isinstance(interval,(tuple,list)) or len(interval)!=2:return '—'
    return '['+fmt(interval[0])+', '+fmt(interval[1])+']'


def metric(row, names):
    metrics=row.get('metrics', {})
    for name in names:
        if name in metrics:
            value=metrics[name]
            if isinstance(value,dict):value=value.get('mean')
            if value is not None:return float(value)
    return None


def markdown_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def plot(root, records):
    if not records:return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.8),constrained_layout=True)
    metric_specs=[(('policy_entropy','entropy','agent_policy_entropy'),'Policy entropy (nats)'),
                  (('agent_q_mean','q_mean','q_value_mean'),'Decoded Q (native logged mean)'),
                  (('global_gradient_norm','gradient_norm','grad_norm','mean_gradient_norm'),'Gradient norm')]
    present=set()
    for index,record in enumerate(records):
        color=COLORS[index%len(COLORS)];label=f"Seed {record['_seed']}"
        history=record['history']
        points=[(r.get('agent_decisions'),avg(r.get('evaluation'))) for r in history]
        points=[(x,y) for x,y in points if x is not None and y is not None]
        if points:
            x,y=zip(*points);axes[0,0].plot(x,y,marker='o',markersize=3,color=color,label=label)
        for axis,(names,title) in zip((axes[0,1],axes[1,0],axes[1,1]),metric_specs):
            points=[(r.get('agent_decisions'),metric(r,names)) for r in history]
            points=[(x,y) for x,y in points if x is not None and y is not None]
            if points:
                x,y=zip(*points);axis.plot(x,y,color=color,label=label);present.add(title)
            axis.set_title(title)
        target_points=[(r.get('agent_decisions'),metric(r,('pi_hat_entropy','target_policy_entropy','target_pi_entropy')))
                       for r in history]
        target_points=[(x,y) for x,y in target_points if x is not None and y is not None]
        if target_points:
            x,y=zip(*target_points)
            axes[0,1].plot(x,y,color=color,linestyle='--',label=f'Target {record["_seed"]}')
            present.add('Policy entropy (nats)')
    control_styles={'random':('--','#555555'),'untrained':(':','#888888'),'always_fire':('-.','#AA4499')}
    for name,(style,color) in control_styles.items():
        values=[avg(r.get('controls',{}).get(name)) for r in records]
        values=[v for v in values if v is not None]
        if values:axes[0,0].axhline(np.mean(values),linestyle=style,color=color,label=name.replace('_',' '))
    axes[0,0].set_title('Development evaluation: undiscounted external return')
    axes[0,0].set_ylabel('Mean episode return');axes[0,0].legend(fontsize=8,ncol=2)
    if 'Policy entropy (nats)' in present:axes[0,1].legend(fontsize=7,ncol=2)
    for axis in axes.flat:
        axis.set_xlabel('Training agent decisions');axis.grid(alpha=.2)
    for axis,(_,title) in zip((axes[0,1],axes[1,0],axes[1,1]),metric_specs):
        if title not in present:axis.text(.5,.5,'Not recorded',transform=axis.transAxes,ha='center')
    fig.suptitle('Executed SpaceInvaders RAM diagnostic; no interpolation of missing runs')
    path=root/'learning_and_diagnostics.png';fig.savefig(path,dpi=150);plt.close(fig)
    outputs=[path.name]
    tested=[r for r in records if heldout(r)]
    if tested:
        fig,axis=plt.subplots(figsize=(8,4.5),constrained_layout=True)
        x=np.arange(len(tested));width=.19
        for index,(name,color) in enumerate(zip(('random','always_fire','untrained','trained'),
                                               ('#777777','#AA4499','#56B4E9','#0072B2'))):
            values=[avg(heldout_bank(r).get(name)) for r in tested]
            positions=[i for i,v in enumerate(values) if v is not None]
            if positions:
                axis.bar(x[positions]+(index-1.5)*width,[values[i] for i in positions],
                    width=width,color=color,label=name.replace('_',' '))
        axis.set_xticks(x,[f'Seed {r["_seed"]}' for r in tested])
        axis.set_ylabel('Mean undiscounted external return')
        axis.set_title('Independent held-out evaluation: identical seed bank per control')
        axis.legend(fontsize=9,ncol=2);axis.grid(axis='y',alpha=.18)
        path=root/'heldout_controls.png';fig.savefig(path,dpi=150);plt.close(fig);outputs.append(path.name)
    return outputs


def run(out='results/atari'):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    records=discover(root);plots=plot(root,records)
    lines=['# Disco103 Atari diagnostic','',
        'This diagnostic uses **actual ALE SpaceInvaders with a stack of four RAM observations and the original MLP agent**. '
        'It tests this integration and training pipeline; it does **not** reproduce the official published pixel-based Atari benchmark. '
        'The report contains only recorded executions.','',
        f'Found **{len(records)}** training-seed records; **{sum(bool(r.get("completed")) for r in records)}** are marked completed. '
        'The intended protocol uses three training seeds, 500,000 agent decisions per seed, '
        '32 development evaluation seeds and 64 independent final test seeds; '
        'the tables report the counts actually saved.','']
    if not records:
        lines += ['No executed training results were found. No learning claim can be made.','']
    else:
        rows=[]
        for record in records:
            last=record['history'][-1];dev=last.get('evaluation',{});test=heldout(record)
            rows.append([record['_seed'],bool(record.get('completed',False)),last.get('agent_decisions','—'),
                last.get('emulator_frames','—'),last.get('updates','—'),fmt(avg(dev)),n_eval(dev) or '—',
                fmt(avg(test)),n_eval(test) or '—'])
        lines += ['## Measured training and evaluation','',
            markdown_table(['Train seed','Complete','Decisions','Emulator frames','Updates','Latest dev return','Dev n','Final test return','Test n'],rows),'',
            'Learning curves show development evaluations. A held-out result is reported only when explicitly recorded separately; '
            'the latest development score is never substituted for an independent final test. '
            'If a run is marked incomplete, its held-out score measures the recorded endpoint rather than the planned decision budget.','',
            '## Controls and parameter changes','']
        rows=[]
        for record in records:
            controls=record.get('controls',{});last=record['history'][-1]
            change=next((record[k] for k in ('policy_parameter_change','policyparameterchange','parameter_change_norm',
                'policy_parameter_change_norm','policyparameterchange_norm') if k in record),None)
            if isinstance(change,dict):change=change.get('norm',change.get('mean'))
            devmean=avg(last.get('evaluation',{}));untrained=avg(controls.get('untrained'))
            delta=devmean-untrained if devmean is not None and untrained is not None else None
            rows.append([record['_seed'],fmt(avg(controls.get('random'))),fmt(avg(controls.get('always_fire'))),
                fmt(untrained),fmt(delta),fmt(change,6)])
        lines += [markdown_table(['Train seed','Random return','Always-fire return','Untrained return','Dev − untrained','Parameter change'],rows),'',
            'Controls use their saved evaluation returns. Always-fire can be a strong game-specific control. '
            'Parameter movement, finite gradients or a score above random alone do not establish learning.','']
        lines += ['## Independent held-out controls','',
            'All four policies use the held-out seed bank saved for that training seed. '
            'These final scores are separate from the development controls above.','']
        rows=[]
        for record in records:
            bank=heldout_bank(record)
            rows.append([record['_seed'],n_eval(bank.get('trained')) or '—']+
                [fmt(avg(bank.get(name))) for name in ('random','always_fire','untrained','trained')])
        lines += [markdown_table(['Train seed','Test n','Random','Always fire','Untrained','Trained'],rows),'',
            'Paired differences below are trained minus the named control on identical held-out evaluation seeds. '
            'The 95% bootstrap intervals quantify evaluation-episode uncertainty for one trained policy; '
            'they do not replace replication across training seeds.','']
        rows=[]
        for record in records:
            comparisons=record.get('heldout_comparisons',{})
            for name in ('untrained','random','always_fire'):
                comparison=comparisons.get(name,{})
                rows.append([record['_seed'],name.replace('_',' '),
                    fmt(comparison.get('mean_difference')),confidence_interval(comparison)])
        lines += [markdown_table(['Train seed','Control','Paired mean difference','Paired bootstrap 95% CI'],rows),'',
            '## Runtime and pipeline checks','']
        rows=[]
        for record in records:
            last=record['history'][-1]
            rows.append([record['_seed'],fmt(record.get('seconds',last.get('seconds')),1),
                fmt(record.get('parameter_change_norm'),6),record.get('all_metrics_finite','—'),
                record.get('weights_unchanged','—')])
        lines += [markdown_table(['Train seed','Recorded seconds','Parameter change norm','All metrics finite','Pretrained weights unchanged'],rows),'']
        final=[avg(heldout(r)) for r in records];final=[v for v in final if v is not None]
        development=[avg(r['history'][-1].get('evaluation',{})) for r in records]
        development=[v for v in development if v is not None]
        lines += ['## Interpretation','']
        if final:
            spread=f'; sample SD across training seeds {np.std(final,ddof=1):.2f}' if len(final)>1 else ''
            lines += [f'Final test mean across **{len(final)}** measured training seeds: **{np.mean(final):.2f}**{spread}. '
                      'Training seeds, rather than individual evaluation episodes, are the replication unit.','']
        else:lines += ['No independent final test result is recorded yet. Development scores are provisional.','']
        paired=[]
        for record in records:
            test=avg(heldout(record));baseline=avg(heldout_bank(record).get('untrained'))
            if test is not None and baseline is not None:paired.append(test-baseline)
        if paired:
            lines += [f'Final return exceeds the held-out untrained control in **{sum(v>0 for v in paired)}/{len(paired)}** measured training-seed pairs; '
                      f'mean difference **{np.mean(paired):.2f}**. '
                      'This is a descriptive comparison across the measured training seeds.','']
        overlap=[]
        for record in records:
            test=heldout(record);testseeds=set(test.get('seeds',[]))
            devseeds=set(s for row in record['history'] for s in evaluation(row.get('evaluation',{})).get('seeds',[]))
            if testseeds and devseeds:overlap.append((record['_seed'],len(testseeds&devseeds)))
        if overlap:
            lines += ['Recorded development/final seed overlap: '+', '.join(f'seed {s}: {n}' for s,n in overlap)+'.','']
        bank_checks=[]
        for record in records:
            bank=heldout_bank(record);trained_seeds=bank.get('trained',{}).get('seeds')
            if trained_seeds is not None:
                matching=all(bank.get(name,{}).get('seeds')==trained_seeds for name in ('random','always_fire','untrained'))
                bank_checks.append(f'seed {record["_seed"]}: {matching}')
        if bank_checks:
            lines += ['Held-out trained/control seed banks match: '+', '.join(bank_checks)+'.','']
        lines += ['A consistent increase over the untrained policy across independent training seeds is evidence for learning in this RAM configuration. '
            'A short flat curve identifies a diagnostic limit, not a failure of the learned rule across Atari. '
            'Q values and gradient norms are pipeline diagnostics; reward scales and behavior differ from Sokoban.','',
            '## Reproducibility','']
        for record in records:
            lines += [f"Seed {record['_seed']}: `{Path(record['_folder']).relative_to(root)}`; config:",
                      '', '```json',json.dumps(record['config'],indent=2,sort_keys=True),'```','']
    if plots:
        lines += ['## Curves','']
        for path in plots:lines += [f'![Learning curve and diagnostics]({path})','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    summary=dict(training_seed_records=len(records),completed_seeds=sum(bool(r.get('completed')) for r in records),
        explicit_final_evaluations=sum(bool(heldout(r)) for r in records),figures=plots,
        interpretation='ALE SpaceInvaders RAM stack4 originalMLP diagnostic; not published pixel benchmark')
    (root/'report_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2));return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='results/atari')
    args=parser.parse_args();run(args.out)
