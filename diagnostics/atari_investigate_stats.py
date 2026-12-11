"""Read-only analysis of the executed Atari runs; no learner or emulator imports.

Only original JSON outputs are read. The synchronized host collector allows an
episode's end to be located on the training-step axis without inventing episode
timestamps: sum each stream's episode lengths and add its earlier dummy reset
calls. Reconstructed physical counters are verified against EVERY update log.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ('entropy', 'pi_hat_entropy', 'global_gradient_norm',
           'global_update_norm', 'actual_parameter_delta_norm', 'policy_kl',
           'target_policy_kl', 'pi_loss', 'q_loss', 'agent_q_mean', 'q_target',
           'total_loss')


def stats(values):
    values = np.asarray(values, np.float64)
    if not values.size:
        return None
    assert np.isfinite(values).all()
    return dict(n=int(values.size), mean=float(values.mean()),
                median=float(np.median(values)), min=float(values.min()),
                max=float(values.max()), p05=float(np.quantile(values, .05)),
                p95=float(np.quantile(values, .95)), p99=float(np.quantile(values, .99)))


def read(path):
    return json.loads(Path(path).read_text())


def episode_end_ticks(episodes, streams):
    """Locate end at a synchronous env.step boundary, not inside its for-loop."""
    cumulative = np.zeros(streams, np.int64)
    previous = np.zeros(streams, np.int64)
    ticks = []
    for row in episodes:
        stream = row['stream']
        assert row['episode'] == previous[stream] + 1
        previous[stream] = row['episode']
        cumulative[stream] += row['agent_decisions']
        # The reset AFTER each earlier terminal consumes one wrapper call but
        # no physical action; the current terminal has not consumed its reset.
        ticks.append(int(cumulative[stream] + row['episode'] - 1))
    ticks = np.asarray(ticks, np.int64)
    assert np.all(np.diff(ticks) >= 0)
    return ticks


def global_physical_steps(ticks, terminal_ticks, streams):
    # A terminal on call k causes the nonphysical reset on call k+1, so only
    # terminal events strictly before k are deducted from the k*streams calls.
    return streams * np.asarray(ticks) - np.searchsorted(terminal_ticks, ticks, side='left')


def moving_average(values, window=100):
    values = np.asarray(values, np.float64)
    if len(values) < window:
        return np.empty(0)
    return np.convolve(values, np.ones(window)/window, 'valid')


def analyze_case(directory):
    result = read(directory/'result.json')
    updates = read(directory/'updates.json')
    episodes = read(directory/'training_episodes.json')
    config = result['config'];streams = config['actor_streams'];length = config['rollout_transitions']
    steps = np.asarray([u['agent_decisions'] for u in updates], np.int64)
    fields = {k: np.asarray([u[k] for u in updates], np.float64) for k in METRICS}
    assert all(u['finite'] == 1 for u in updates)
    assert (fields['actual_parameter_delta_norm'] > 0).all()
    end_ticks = episode_end_ticks(episodes, streams)
    first_update_collection = int(np.ceil(config['replay_batch']/streams))
    update_ticks = (np.arange(len(updates)) + first_update_collection) * length
    reconstructed = global_physical_steps(update_ticks, end_ticks, streams)
    np.testing.assert_array_equal(reconstructed, steps)
    episode_steps = global_physical_steps(end_ticks, end_ticks, streams)
    assert np.max(episode_steps) <= steps[-1]
    bins = []
    for lo, hi in ((0, 50000), (50000, 100000), (100000, 250000),
                   (250000, 500501), (450000, 500501)):
        select = (steps >= lo) & (steps < hi)
        es = [e for e, step in zip(episodes, episode_steps) if lo <= step < hi]
        mean_h = float(fields['entropy'][select].mean())
        mean_hat_h = float(fields['pi_hat_entropy'][select].mean())
        bins.append(dict(start_decisions=lo, end_decisions_exclusive=hi,
            update_count=int(select.sum()),
            metric_stats={k:stats(v[select]) for k,v in fields.items()},
            target_entropy_minus_policy_entropy=stats((fields['pi_hat_entropy']-fields['entropy'])[select]),
            q_target_minus_logged_q_proxy=stats((fields['q_target']-fields['agent_q_mean'])[select]),
            effective_actions_from_mean_entropy=float(np.exp(mean_h)),
            effective_target_actions_from_mean_entropy=float(np.exp(mean_hat_h)),
            completed_episode_count=len(es),
            episode_return=stats([e['external_return'] for e in es]),
            episode_length=stats([e['agent_decisions'] for e in es]),
            completed_episode_score_per_decision=(sum(e['external_return'] for e in es)/sum(e['agent_decisions'] for e in es)) if es else None,
            terminated=sum(e['terminated'] for e in es),truncated=sum(e['truncated'] for e in es)))
    smoothed = moving_average(fields['entropy'])
    crossings = {}
    for h in (1.6, 1.4, 1.2, 1., .8, .5):
        where = np.flatnonzero(smoothed < h)
        crossings[str(h)] = int(steps[99+where[0]]) if len(where) else None
    points = []
    for budget in (10000, 20000, 50000, 100000, 250000, 500000):
        select = steps <= budget
        index = int(np.flatnonzero(select)[-1])
        points.append(dict(at_or_before_decisions=budget, actual_decisions=int(steps[index]),
                          **{k:float(v[index]) for k,v in fields.items()}))
    numeric_summary = {k:stats(v) for k,v in fields.items()}
    q_and_td_note = ('q_target minus agent_q_mean is a difference of unmasked logged means with different time shapes '
        '(T target versus T+1/all-action Q); it is NOT a taken-action TD error or a Q-versus-Monte-Carlo calibration test.')
    report = dict(seed=config['seed'],completed=result['completed'],
        decisions=int(steps[-1]),frames=result['emulator_frames'],updates=len(updates),
        source_hashes={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                       for name in ('result.json','updates.json','training_episodes.json')},
        all_updates_finite=True,all_updates_change_parameters=True,
        update_norm_matches_actual_parameter_delta_max_abs=float(np.max(np.abs(fields['global_update_norm']-fields['actual_parameter_delta_norm']))),
        all_update_physical_counters_reconstructed_exactly=True,
        episode_step_reconstruction='Exact at the end of the synchronous 8-stream env.step call; can be at most 7 later physical decisions than the instant the episode record was appended inside that call. Validated against every saved learner-update physical counter.',
        episode_records=len(episodes),terminated=sum(e['terminated'] for e in episodes),
        truncated=sum(e['truncated'] for e in episodes),
        complete_episode_return=stats([e['external_return'] for e in episodes]),
        complete_episode_length=stats([e['agent_decisions'] for e in episodes]),
        recent100_training_return=stats([e['external_return'] for e in episodes[-100:]]),
        metrics=numeric_summary,intervals=bins,point_metrics=points,
        first_100_update_average_entropy_below=crossings,
        development_curve=[dict(agent_decisions=h['agent_decisions'],mean_return=h['evaluation']['mean_return'],
            std_return=h['evaluation']['std_return'],episode_count=len(h['evaluation']['returns'])) for h in result['history']],
        heldout_means={k:v['mean_return'] for k,v in result['heldout_evaluation'].items()},
        heldout_comparisons=result['heldout_comparisons'],q_proxy_caveat=q_and_td_note,
        missing_data=['Training action frequencies and per-state policy logits were not saved in JSON.',
                      'Replay age, taken-action TD errors, Monte Carlo Q calibration and per-loss gradients cannot be inferred from these aggregate logs.',
                      'Per-update policy/target statistics are replay-batch diagnostics, not current-policy on-policy population estimates.'])
    trace = dict(steps=steps,fields=fields,episodes=episodes,episode_steps=episode_steps)
    return report,trace


def render(root,reports,traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=('#0072B2','#D55E00','#009E73')
    fig,axes=plt.subplots(2,3,figsize=(14,7.5),constrained_layout=True)
    for report,trace,color in zip(reports,traces,colors):
        seed=report['seed'];steps=trace['steps'];fields=trace['fields'];label=f'Seed {seed}'
        dev=report['development_curve']
        axes[0,0].plot([x['agent_decisions'] for x in dev],[x['mean_return'] for x in dev],marker='o',color=color,label=label)
        x=steps[99:]
        axes[0,1].plot(x,moving_average(fields['entropy']),color=color,label=label)
        axes[0,1].plot(x,moving_average(fields['pi_hat_entropy']),color=color,linestyle='--',linewidth=.8)
        for axis,key in ((axes[0,2],'policy_kl'),(axes[1,1],'global_gradient_norm')):
            axis.plot(x,moving_average(fields[key]),color=color,label=label)
        es=trace['episodes']
        axes[1,0].plot(trace['episode_steps'][49:],moving_average([e['external_return'] for e in es],50),color=color,label=label)
        axes[1,2].plot(x,moving_average(fields['agent_q_mean']),color=color,label=label)
    titles=('Development external return','Replay policy entropy (target dashed)','Actual before/after policy KL',
            'Training external return: trailing 50 completed episodes','Global gradient norm','Decoded logged Q mean')
    for axis,title in zip(axes.flat,titles):
        axis.set_title(title,fontsize=10);axis.set_xlabel('Real training agent decisions');axis.grid(alpha=.2)
    axes[0,0].axhline(285,color='#666666',linestyle='--',linewidth=.8,label='Always fire dev')
    axes[0,1].axhline(np.log(6),color='#666666',linestyle=':',linewidth=.8)
    axes[0,2].set_yscale('log')
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('Existing Atari runs: JSON-only diagnostics; no new training',fontsize=13)
    fig.savefig(root/'stats_diagnostics.png',dpi=160);plt.close(fig)


def run(source='results/atari',out='results/atari_investigation'):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    reports=[];traces=[]
    for seed in range(3):
        report,trace=analyze_case(Path(source)/f'seed{seed}')
        reports.append(report);traces.append(trace)
    (root/'stats.json').write_text(json.dumps(dict(cases=reports,scope='Original JSON-only read-only analysis; no emulator, checkpoint evaluation, optimizer step, or Runpod call.'),indent=2)+'\n')
    render(root,reports,traces)
    lines=['# Existing Atari run statistics','',
        'This analysis reads only the original JSON outputs. It takes no training or environment steps. '
        'It does not identify action preferences; those require a frozen-policy probe.','',
        '| Seed | Held-out before → after | Mean entropy first 50k | Mean entropy last 50k | Last 100 training return | Last 50k policy KL |',
        '|---|---:|---:|---:|---:|---:|']
    for r in reports:
        first=r['intervals'][0];last=r['intervals'][-1]
        lines.append(f"| {r['seed']} | {r['heldout_means']['untrained']:.1f} → {r['heldout_means']['trained']:.1f} | "
                     f"{first['metric_stats']['entropy']['mean']:.3f} | {last['metric_stats']['entropy']['mean']:.3f} | "
                     f"{r['recent100_training_return']['mean']:.1f} | {last['metric_stats']['policy_kl']['mean']:.3e} |")
    lines+=['',
        '**The failed Atari runs are not experiencing the same nearly uniform-policy stagnation observed in Sokoban.** '
        'Replay policy entropy falls in all three, targets are usually slightly sharper, and actual update KL remains measurable. '
        'Low entropy alone does not explain failure: seed 0 has the lowest late entropy and the highest return.','',
        '**Seed 2 becomes selective unusually early.** At approximately 20k decisions its logged policy entropy is 0.858, '
        'versus 1.665 and 1.774 in seeds 0/1. During the first 50k, mean entropy is 1.167 versus 1.643/1.763. '
        'This is consistent with early specialization, but the logs do not say which action it favored or whether that caused the later regression.','',
        '**Both reward rate and episode length distinguish the good run.** For episodes ending after 250k decisions, '
        'mean training return is 252.4/153.5/134.9 and mean length 681.6/564.6/582.1 across seeds 0/1/2. '
        'Corresponding score per completed-episode decision is 0.370/0.272/0.232. '
        'All recorded episodes terminate naturally; none reaches the cap. Training and held-out results agree qualitatively, '
        'so the poor runs cannot be explained only by final evaluation sampling.','',
        '**No numerical optimization failure appears in the available logs.** All recorded updates are finite and change parameters. '
        'Global gradient maxima are 6.07/4.66/5.71; the largest parameter update in each seed is its first warm-up update (about 0.29), '
        'and later update norms remain nonzero. This does not exclude loss competition or incorrect gradient direction.','',
        '**Q calibration remains unresolved by these aggregate logs.** Q means and targets rise together, but their difference is not a TD error: '
        'the mean Q includes all actions and T+1 positions, whereas the target covers T transitions. '
        'Raw Q around 40–75 is not automatically overestimation here: Atari rewards accumulate, unlike the Sokoban single +10 bound.','',
        'Episode end-step reconstruction uses the synchronized 8-stream collector and one dummy call after each completed episode. '
        'Every reconstructed learner-update physical counter exactly matches the saved counter. Episode bins refer to the end of '
        'the shared environment-step call, at most 7 physical decisions after the inside-loop append event. '
        'Training episode averages condition on completion and contain changing policies; they are not frozen-policy evaluation estimates.','',
        'The 100-update-smoothed first entropy<1.2 point occurs at 189,602/360,602/23,928 decisions for seeds 0/1/2. '
        'These are descriptive stopping times, not causal thresholds or independent observations.','',
        'The most useful follow-up from these logs is to measure action preferences and state dependence on the frozen checkpoints, '
        'then compare the learned policy with constant-action and state-independent action-mixture controls. '
        'This tests whether the clear scoring gain represents spatially useful behavior or merely a favorable action bias.','',
        'Reproduce: `python3 -m diagnostics.atari_investigate_stats --source results/atari --out results/atari_investigation`.','',
        '![Existing-run diagnostics](stats_diagnostics.png)','']
    (root/'stats.md').write_text('\n'.join(lines))
    print(json.dumps(dict(cases=len(reports),all_update_counters_match=all(r['all_update_physical_counters_reconstructed_exactly'] for r in reports),output=str(root)),indent=2))
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',default='results/atari')
    parser.add_argument('--out',default='results/atari_investigation');args=parser.parse_args();run(args.source,args.out)
