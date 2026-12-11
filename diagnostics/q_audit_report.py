"""Render executed frozen-checkpoint Q probes; never launch training or probes.

Only JSON summaries written by q_trajectories/q_branches/q_counterfactual are
used as experimental evidence. Missing results stay missing. Matplotlib is
imported only for static figures; this module has no JAX/runtime dependency.
"""
import argparse
import json
from pathlib import Path

import numpy as np

STAGES = ('fixed_initial', 'fixed_matched50k', 'fixed_original50k',
          'fixed_uniform200k', 'random_initial', 'random_matched50k')
LABELS = dict(fixed_initial='Fixed initial', fixed_matched50k='Fixed 50k matched',
              fixed_original50k='Fixed 50k original cadence', fixed_uniform200k='Fixed 200k',
              random_initial='Random initial', random_matched50k='Random 50k matched')
COLORS = ('#0072B2', '#D55E00', '#009E73')


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def sort_key(record):
    case = record.get('case', record)
    stage = case.get('stage', '')
    return (STAGES.index(stage) if stage in STAGES else len(STAGES), case.get('seed', -1))


def field(record, *keys, default=None):
    value = record
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def number(value, digits=3, percent=False):
    if value is None or not np.isfinite(float(value)):
        return '—'
    return f'{100*float(value):.{digits}f}%' if percent else f'{float(value):.{digits}f}'


def mean(record, group, metric):
    return field(record, group, metric, 'mean')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
                      '| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(str(value) for value in row)+' |' for row in rows])


def completed_trajectories(root):
    # Read per-case files as well as aggregate: a killed process may have fully
    # written several cases without reaching its final aggregate save.
    reports = {}
    for record in read_json(root/'trajectory_summary.json', []) or []:
        if 'case' in record:
            reports[record['case']['name']] = record
    for path in root.glob('*__seed*/summary.json'):
        record = read_json(path)
        if record and 'all' in record and 'case' in record:
            reports[record['case']['name']] = record
    return sorted(reports.values(), key=sort_key)


def completed_branches(root):
    reports = {}
    records = read_json(root/'branches'/'summary.json', [])
    if records is None:
        records = read_json(root/'branches'/'summary.progress.json', [])
    for record in records or []:
        if 'states' in record:
            reports[record['case']['name']] = record
    for path in (root/'branches').glob('*__seed*/summary.json'):
        record = read_json(path)
        if record and 'states' in record:
            reports[record['case']['name']] = record
    return sorted(reports.values(), key=sort_key)


def completed_counterfactuals(root):
    reports = {}
    for record in read_json(root/'counterfactual_summary.json', []) or []:
        if 'modes' in record:
            reports[(record['case']['name'], Path(record['batch_path']).name)] = record
    for path in root.glob('*__seed*/counterfactual_sample*.json'):
        record = read_json(path)
        if record and 'modes' in record:
            reports[(record['case']['name'], Path(record['batch_path']).name)] = record
    return sorted(reports.values(), key=lambda r: (sort_key(r), r['batch_path']))


def _points(records, stage, metric):
    return [metric(r) for r in records if r['case']['stage'] == stage]


def figures(root, trajectories, branches):
    if not trajectories and not branches:
        return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 130})
    outputs = []
    if trajectories:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
        for axis, stages, title in zip(axes, (STAGES[:4], STAGES[4:]), ('Fixed two-box', 'Random two-box validation')):
            for seed in (0, 1, 2):
                records = {r['case']['stage']: r for r in trajectories if r['case']['seed'] == seed}
                available = [s for s in stages if s in records]
                x = [stages.index(s) for s in available]
                color = COLORS[seed]
                axis.plot(x, [mean(records[s], 'all', 'q_chosen') for s in available],
                          marker='o', color=color, label=f'Q, seed {seed}')
                axis.plot(x, [mean(records[s], 'all', 'mc_return') for s in available],
                          marker='x', linestyle='--', color=color, label=f'MC, seed {seed}')
            axis.axhline(10, color='#666666', linewidth=1, linestyle=':', label='Return bound +10')
            axis.set_xticks(range(len(stages)), ['Initial' if 'initial' in s else
                '50k matched' if 'matched50k' in s else '50k original' if 'original50k' in s else '200k'
                for s in stages], rotation=15)
            axis.set_title(title); axis.set_ylabel('Raw external-return units')
            axis.grid(alpha=.18)
        axes[0].legend(fontsize=8, ncol=2)
        fig.suptitle('Taken-action decoded Q vs complete discounted Monte Carlo return')
        path = root/'q_vs_mc.png';fig.savefig(path);plt.close(fig);outputs.append(path.name)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
        for seed in (0, 1, 2):
            for axis, metric in zip(axes, ('advantage', 'target_logp_lift')):
                points = [(STAGES.index(r['case']['stage']), mean(r, 'solving_actions', metric))
                          for r in trajectories if r['case']['seed'] == seed]
                points = [(x, y) for x, y in points if y is not None]
                if points:
                    x, y = zip(*points)
                    axis.scatter(np.asarray(x)+(seed-1)*.09, y, color=COLORS[seed], label=f'Seed {seed}')
                axis.axhline(0, color='#666666', linewidth=1)
                axis.set_xticks(range(len(STAGES)), ['Fixed init', 'Fixed 50k\nmatched', 'Fixed 50k\noriginal',
                    'Fixed 200k', 'Random init', 'Random 50k'], fontsize=8)
                axis.grid(alpha=.18)
        axes[0].set_title('Advantage on the final solving action')
        axes[0].set_ylabel('Native unnormalized advantage')
        axes[1].set_title('Policy target on the final solving action')
        axes[1].set_ylabel('log π̂(taken action) − log π(taken action)')
        axes[1].legend(fontsize=8)
        fig.suptitle('Outcome-conditioned descriptions; missing points mean no sampled solve')
        path=root/'solving_action_targets.png';fig.savefig(path);plt.close(fig);outputs.append(path.name)

    if branches:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
        for seed in (0, 1, 2):
            points = []
            for record in branches:
                if record['case']['seed'] != seed:continue
                state = next((s for s in record['states'] if s['state']=='ready_to_solve'), None)
                if state:
                    arm=next(a for a in state['action_arms'] if a['action']==1)
                    points.append((STAGES.index(record['case']['stage']), arm))
            if not points:continue
            x=np.array([p[0] for p in points])+(seed-1)*.07
            axes[0].scatter(x,[p[1]['predicted_q'] for p in points],color=COLORS[seed],label=f'Q seed {seed}')
            axes[1].scatter(x,[p[1]['mean_target_logp_lift'] for p in points],color=COLORS[seed],label=f'Seed {seed}')
        axes[0].axhline(10,color='#444444',linestyle='--',label='Exact Q(right) = 10')
        axes[1].axhline(0,color='#444444',linewidth=1)
        for axis in axes:
            axis.set_xticks(range(4),['Initial','50k matched','50k original','200k']);axis.grid(alpha=.18)
            axis.legend(fontsize=8)
        axes[0].set_ylabel('Raw Q(right)');axes[0].set_title('Same ready-to-solve state, immediate winning action')
        axes[1].set_ylabel('log π̂(right) − log π(right)');axes[1].set_title('Native target after forced winning action')
        path=root/'ready_to_solve.png';fig.savefig(path);plt.close(fig);outputs.append(path.name)
    return outputs


def run(out='results/q_audit', runtime=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    trajectories=completed_trajectories(root)
    branches=completed_branches(root)
    counterfactuals=completed_counterfactuals(root)
    plots=figures(root,trajectories,branches)
    lines=['# Disco103 Q-value audit', '',
        f'Executed evidence: **{len(trajectories)}/18** frozen-policy checkpoint cases, '
        f'**{len(branches)}/12** fixed-puzzle action-branch cases, and '
        f'**{len(counterfactuals)}** saved-batch counterfactual probes. Missing cases are not inferred.','',
        'These probes take **zero optimizer steps**. They retain the original agent, pretrained learned update, '
        'learning rate 3e-4, uniform-replay checkpoints, sparse completion reward and environment. '
        'They cannot establish that any proposed training change improves learning.','']
    if trajectories:
        excess=[mean(r,'all','q_minus_mc') for r in trajectories]
        large=sum(mean(r,'all','q_chosen') > 10 for r in trajectories)
        lines += [f'Mean taken-action Q exceeds complete Monte Carlo return in '
            f'**{sum(x>0 for x in excess)}/{len(excess)}** measured cases; case-level mean bias ranges '
            f'from **{min(excess):.3f} to {max(excess):.3f}** raw return units. '
            f'Mean taken-action Q itself exceeds the +10 return bound in **{large}/{len(excess)}** cases.','',
            'Q is decoded with the official categorical expectation followed by the inverse signed-hyperbolic transform exactly once. '
            'The categorical support ±300 is in transformed units. Each episode has only one terminal +10 reward, so raw Q above 10 '
            'violates the external-return bound; an individual realized Q−MC error also contains Monte Carlo noise.','',
            '## Complete-episode calibration','',
            'Rows average all valid actions in the first complete episode of each stream, using γ=.997. '
            'The Q/MC/bias columns weight transitions; per-episode errors are retained in each case’s `episodes.csv`. '
            'Random validation boards are sampled with balanced reset IDs. Training seeds remain the experimental replication unit.','']
        rows=[]
        for r in trajectories:
            c=r['case'];rows.append([LABELS.get(c['stage'],c['stage']),c['seed'],
                f"{r['successful_episodes']}/{r['episodes']}",number(r['success_rate'],1,True),
                number(mean(r,'all','q_chosen')),number(mean(r,'all','mc_return')),
                number(mean(r,'all','q_minus_mc')),number(field(r,'all','fraction_chosen_q_above_10'),1,True)])
        lines += [table(['Checkpoint','Seed','Solves','Success','Q taken','MC','Q−MC','Q>10'],rows),'']
        lines += ['### Successful and unsuccessful episode transitions','',
            'These conditional groups select episodes by their realized outcome. A higher successful-episode MC return is guaranteed by this selection; '
            'their Q/error differences alone do not establish action-value calibration or causal ranking. '
            'Use the unconditional results above and the same-state action branches below for those questions.','']
        rows=[]
        for r in trajectories:
            c=r['case'];rows.append([LABELS.get(c['stage'],c['stage']),c['seed'],
                number(mean(r,'successful_trajectory_transitions','q_chosen')),
                number(mean(r,'successful_trajectory_transitions','mc_return')),
                number(mean(r,'successful_trajectory_transitions','q_minus_mc')),
                number(mean(r,'unsuccessful_trajectory_transitions','q_chosen')),
                number(mean(r,'unsuccessful_trajectory_transitions','mc_return')),
                number(mean(r,'unsuccessful_trajectory_transitions','q_minus_mc'))])
        lines += [table(['Checkpoint','Seed','Success Q','Success MC','Success Q−MC',
                         'Failure Q','Failure MC','Failure Q−MC'],rows),'']
        lines += ['## Native advantages and policy targets','',
            '“Solve adv/lift” refer to the terminal action that completed a sampled puzzle. '
            'Lift is log π̂(action)−log π(action); positive values strengthen its target probability. '
            'These groups condition on realized success and are descriptive, so comparing them with failed trajectories alone does not prove incorrect action ranking. '
            'Entropy and KL use all valid first-episode transitions; KL direction is target π̂ to current π.','']
        rows=[]
        for r in trajectories:
            c=r['case'];rows.append([LABELS.get(c['stage'],c['stage']),c['seed'],
                number(mean(r,'solving_actions','advantage')),number(mean(r,'solving_actions','target_logp_lift')),
                number(mean(r,'all','policy_entropy')),number(mean(r,'all','target_policy_entropy')),
                number(mean(r,'all','target_to_current_policy_kl'))])
        lines += [table(['Checkpoint','Seed','Solve adv','Solve lift','H(π)','H(π̂)','KL(π̂∥π)'],rows),'']
        maxerr=max(r.get('max_terminal_retrace_target_minus_reward',float('nan')) for r in trajectories)
        lines += [f'Maximum observed absolute terminal Retrace-target minus terminal reward: **{number(maxerr,6)}**. '
            'This checks terminal bootstrapping in the sampled data; source parity and numerical tests are separate evidence. '
            'A nonterminal bootstrapped target above 10 can arise from miscalibrated successor values even when Retrace and terminal masking are implemented correctly.','']
    else:
        lines += ['No complete-episode result has been measured yet. Q overestimation and policy-target claims are pending executed probes.','']

    if branches:
        lines += ['## Same-state action-conditioned values','',
            'Each native observation is held fixed while the first action is assigned uniformly across four balanced arms. '
            'Continuation actions come from the frozen policy. This estimates Qπ(s,a) without selecting states by eventual success. '
            'For the ready-to-solve state, Right terminates immediately and its exact return is +10. '
            'The table reports this arm; its original native 28×64 policy-target computation retains the uniform behavior probability at that first action.','']
        rows=[]
        for r in branches:
            state=next((s for s in r['states'] if s['state']=='ready_to_solve'),None)
            if state is None:continue
            arm=next(a for a in state['action_arms'] if a['action']==1)
            c=r['case'];rows.append([LABELS.get(c['stage'],c['stage']),c['seed'],number(arm['predicted_q']),
                number(arm['mean_discounted_mc']),number(arm['current_action_probability']),
                number(arm['target_chosen_action_probability']),number(arm['mean_advantage']),
                number(arm['mean_target_logp_lift'])])
        lines += [table(['Checkpoint','Seed','Q(right)','Exact MC','π(right)','π̂(right)','Adv','Lift'],rows),'']
    else:
        lines += ['Same-state branch measurements are pending. Outcome-conditioned trajectory summaries alone do not settle action ranking.','']

    if counterfactuals:
        lines += ['## Matched-input Q sensitivity','',
            'Only online and target Q logits are changed for an identical saved trajectory, checkpoint meta-state and pretrained update rule. '
            'Clip constrains decoded Q to [0,10], Zero sets Q to zero, and +40 adds a common raw-value offset. '
            'These are diagnostic interventions on target generation; they are not applied to training. '
            'The round-trip control decodes and reencodes Q without changing its intended raw value. '
            'Prefer a saved successful batch when available; rows with no solving action cannot measure solving-action sensitivity.','']
        chosen={}
        for r in counterfactuals:
            name=r['case']['name']
            previous=chosen.get(name)
            if previous is None or ('success' in Path(r['batch_path']).stem and 'success' not in Path(previous['batch_path']).stem):chosen[name]=r
        rows=[]
        for r in sorted(chosen.values(),key=sort_key):
            c=r['case'];m=r['modes'];solve=field(m,'native','solving_actions','transitions',default=0)
            rows.append([LABELS.get(c['stage'],c['stage']),c['seed'],solve,
                number(field(m,'clip','solving_actions','adv_paired_delta','mean')),
                number(field(m,'clip','solving_actions','selected_target_logp_lift_paired_delta','mean')),
                number(field(m,'zero','solving_actions','selected_target_logp_lift_paired_delta','mean')),
                number(field(m,'plus40','solving_actions','selected_target_logp_lift_paired_delta','mean')),
                number(field(m,'roundtrip','native_paired_differences_all_positions','pi_hat','maximum_absolute'),6)])
        lines += [table(['Checkpoint','Seed','Solve n','Clip Δadv','Clip Δlift','Zero Δlift','+40 Δlift','Roundtrip max Δπ̂'],rows),'',
            'A paired lift change demonstrates that Q inputs affect this fixed target computation. It does not demonstrate improved exploration, '
            'better parameter updates, or a successful end-to-end learning fix. Terminal exact-return checks, state-matched values and these controlled input interventions '
            'must be interpreted together.','']
    else:
        lines += ['Matched-input counterfactual measurements are pending; no causal Q-input effect is asserted.','']

    if plots:
        lines += ['## Figures','']
        for plot in plots:lines += [f'![{plot.removesuffix(".png").replace("_"," ")}]({plot})','']
    runtime_path=Path(runtime) if runtime else root/'runtime.json'
    runtime_record=read_json(runtime_path)
    lines += ['## Validation and limits','',
        'Source audit: [Q_MATH_AUDIT.md](../../diagnostics/Q_MATH_AUDIT.md). '
        'Numerical test source: [test_q_math.py](../../diagnostics/test_q_math.py). '
        'Those links describe the audit; test execution is claimed only when recorded below.','']
    if runtime_record is not None:
        lines += ['Recorded runtime/test metadata:', '', '```json',json.dumps(runtime_record,indent=2,sort_keys=True),'```','']
    else:
        lines += ['No runtime/test status file was supplied, so this report does not claim that numerical tests passed.','']
    lines += ['No implementation bug or effective training remedy is inferred solely from miscalibrated values. '
        'The checkpoint comparisons use frozen policies; they do not rerun training, vary parameters, or validate a new learning rule. '
        'Any next training experiment must target a specific mechanism supported by these measured probes.','']
    report=root/'REPORT.md';report.write_text('\n'.join(lines))
    manifest=dict(trajectory_cases=len(trajectories),branch_cases=len(branches),counterfactual_batches=len(counterfactuals),
                  figures=plots,report=str(report),runtime_metadata=runtime_record is not None)
    (root/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2));return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='results/q_audit')
    parser.add_argument('--runtime');args=parser.parse_args();run(args.out,args.runtime)
