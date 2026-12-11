"""Build replay-freshness summaries and figures from completed measured runs.

No missing run or successful-action exposure is imputed as a zero. Bands are
between-seed sample SD, not confidence intervals. Physical-step curve means use
the mean measured x coordinate for each common checkpoint; individual measured
points are also shown. Exact update-count comparisons are saved separately.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

COLORS = {0: '#65758b', 2: '#278b68', 8: '#d17a27'}
LABELS = {0: 'Uniform replay', 2: '2 fresh + 62 replay', 8: '8 fresh + 56 replay'}
TASKS = ('fixed_two', 'randomized_two')
WEIGHTED_METRICS = (
    'success_logp_delta',
    'success_target_logp_delta',
    'success_probability_delta',
    'positive_success_update_fraction',
)


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _mean(values):
    values = [float(x) for x in values if _number(x)]
    return statistics.mean(values) if values else None


def _sd(values):
    values = [float(x) for x in values if _number(x)]
    return statistics.stdev(values) if len(values) > 1 else None


def _read_runs(root):
    runs = []
    for path in sorted(Path(root).glob('*/result.json')):
        run = json.loads(path.read_text())
        if not run.get('completed', False):
            continue
        if not run.get('history'):
            raise ValueError(f'Completed run has no history: {path}')
        run['_source'] = str(path)
        runs.append(run)
    return runs


def _key(run):
    config = run['config']
    return (config['task'], int(config['fresh_trajectories']),
            int(config.get('collections_per_update', 4)))


def _groups(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[_key(run)].append(run)
    for key, values in grouped.items():
        values.sort(key=lambda r: int(r['config']['seed']))
        seeds = [r['config']['seed'] for r in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f'Duplicate seed in condition {key}: {seeds}')
    return dict(sorted(grouped.items()))


def _row_at_update(run, update):
    matches = [row for row in run['history'] if int(row['updates']) == update]
    # Prefer the actual common checkpoint if a final row shares its update.
    preferred = [row for row in matches if row.get('checkpoint') == f'update{update}']
    return (preferred or matches or [None])[0]


def _success_exposures(run):
    return sum(float(h.get('metrics', {}).get('success_terminal_count', 0))
               for h in run['history'])


def _weighted(runs, metric):
    numerator = denominator = 0.0
    for run in runs:
        for row in run['history']:
            metrics = row.get('metrics', {})
            count = metrics.get('success_terminal_count', 0)
            value = metrics.get(metric)
            if _number(count) and count > 0 and _number(value):
                numerator += float(value) * float(count)
                denominator += float(count)
    return numerator / denominator if denominator else None


def _summary(grouped):
    summaries = []
    for (task, fresh, cadence), runs in grouped.items():
        first = [r['history'][0] for r in runs]
        last = [r['history'][-1] for r in runs]
        common = [_row_at_update(r, 200) for r in runs]
        metrics_names = sorted({name for row in last for name in row.get('metrics', {})})
        initial = [h['evaluation']['success_rate'] for h in first]
        final = [h['evaluation']['success_rate'] for h in last]
        item = dict(
            task=task, fresh_trajectories=fresh, collections_per_update=cadence,
            n=len(runs), seeds=[r['config']['seed'] for r in runs],
            evaluation_initial=_mean(initial), evaluation_initial_by_seed=initial,
            evaluation_final=_mean(final), evaluation_by_seed=final,
            evaluation_sd=_sd(final),
            evaluation_gain=_mean([end - start for start, end in zip(initial, final)]),
            evaluation_gain_by_seed=[end - start for start, end in zip(initial, final)],
            train_initial=_mean([h['train']['success_rate'] for h in first]),
            train_final=_mean([h['train']['success_rate'] for h in last]),
            train_by_seed=[h['train']['success_rate'] for h in last],
            greedy_final=_mean([h.get('greedy', {}).get('success_rate') for h in last]),
            common_update_count=200,
            common_200_n=sum(h is not None for h in common),
            common_200_evaluation=_mean([
                h['evaluation']['success_rate'] if h else None for h in common]),
            common_200_evaluation_by_seed=[
                h['evaluation']['success_rate'] if h else None for h in common],
            common_200_train=_mean([
                h['train']['success_rate'] if h else None for h in common]),
            common_200_physical_steps=[h['steps'] if h else None for h in common],
            final_updates=[h['updates'] for h in last],
            final_physical_steps=[h['steps'] for h in last],
            final_interaction_slots=[h.get('interaction_slots') for h in last],
            total_online_successes=sum(int(h.get('successful_episodes', 0))
                                       for r in runs for h in r['history']),
            total_episodes=sum(int(h.get('episodes', 0))
                               for r in runs for h in r['history']),
            successful_terminal_replay_exposures=sum(_success_exposures(r) for r in runs),
            parameter_change_by_seed=[r.get('parameter_change_norm') for r in runs],
            final_interval_metrics={
                metric: (None if fresh == 0 and metric in ('forced_fresh_behaviour_kl', 'forced_fresh_policy_kl')
                         else _mean([h.get('metrics', {}).get(metric) for h in last]))
                for metric in metrics_names},
            final_interval_metrics_by_seed=[h.get('metrics', {}) for h in last],
            source_files=[r['_source'] for r in runs],
        )
        for metric in WEIGHTED_METRICS:
            item['weighted_' + metric] = _weighted(runs, metric)
            item['weighted_' + metric + '_by_seed'] = [_weighted([r], metric) for r in runs]
        summaries.append(item)
    return summaries


def _csv_rows(runs, scope):
    output = []
    for run in runs:
        config = run['config']
        for row in run['history']:
            result = dict(scope=scope, task=config['task'],
                          fresh_trajectories=config['fresh_trajectories'],
                          seed=config['seed'], learning_rate=config.get('learning_rate'),
                          budget_physical_steps=config.get('physical_steps'),
                          collections_per_update=config.get('collections_per_update', 4),
                          config_json=json.dumps(config, sort_keys=True),
                          checkpoint=row.get('checkpoint'),
                          steps=row['steps'], updates=row['updates'],
                          interaction_slots=row.get('interaction_slots'))
            for name, value in row.items():
                if name not in ('metrics', 'train', 'evaluation', 'greedy') and not isinstance(value, (dict, list)):
                    result[name] = value
            for split in ('train', 'evaluation', 'greedy'):
                for name, value in row.get(split, {}).items():
                    if not isinstance(value, (dict, list)):
                        result[split + '_' + name] = value
            result.update(row.get('metrics', {}))
            output.append(result)
    return output


def _checkpoint_key(row, index, length):
    if row.get('checkpoint') == 'final':
        # A resumed run may retain an earlier budget's final checkpoint. Keep
        # it separate from the newest final, aligning common history positions
        # across seeds rather than exact (slightly variable) physical steps.
        return 'final' if index == length - 1 else f'prior_budget_final_{index}'
    if row.get('checkpoint'):
        return row['checkpoint']
    if index == 0:
        return 'initial'
    if index == length - 1:
        return 'final'
    return 'update' + str(int(row['updates']))


def _curve(runs, value, xfield='steps'):
    """Align measured checkpoints rather than interpolate different step grids."""
    points = defaultdict(list)
    order = {}
    for run in runs:
        history = run['history']
        for i, row in enumerate(history):
            y = value(row)
            if not _number(y) or not _number(row.get(xfield)):
                continue
            key = _checkpoint_key(row, i, len(history))
            order.setdefault(key, i)
            points[key].append((float(row[xfield]), float(y)))
    output = []
    for key in sorted(points, key=lambda k: (order[k], k == 'final')):
        xs, ys = zip(*points[key])
        output.append((_mean(xs), _mean(ys), _sd(ys), key))
    return output


def _label(key):
    _, fresh, cadence = key
    label = LABELS.get(fresh, f'{fresh} fresh')
    if cadence != 4:
        label += f' · {cadence} collection(s)/update'
    return label


def _plot_line(ax, key, runs, value, xfield='steps', clip=None, sd=True):
    import numpy as np
    points = _curve(runs, value, xfield)
    if not points:
        return False
    color = COLORS.get(key[1], '#7754a6')
    x, y, spread, _ = zip(*points)
    ax.plot(x, y, marker='o', markersize=4, color=color, label=_label(key),
            linestyle='-' if key[2] == 4 else '--', linewidth=1.8)
    if sd:
        known = [(a, b, c) for a, b, c, _ in points if c is not None]
        if len(known) > 1:
            xx, yy, ss = map(np.asarray, zip(*known))
            low, high = yy - ss, yy + ss
            if clip:
                low = np.maximum(clip[0], low)
                high = np.minimum(clip[1], high)
            ax.fill_between(xx, low, high, color=color, alpha=.12, linewidth=0)
    # These faint points are the actual seed measurements; mean x values above
    # can differ slightly because episode reset frequency changes physical steps.
    for run in runs:
        actual = [(h[xfield], value(h)) for h in run['history']
                  if _number(h.get(xfield)) and _number(value(h))]
        if actual:
            xx, yy = zip(*actual)
            ax.scatter(xx, yy, s=10, alpha=.32, color=color, zorder=2)
    return True


def _format_axes(ax, xfield='steps'):
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ax.grid(alpha=.22)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    if xfield == 'steps':
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x / 1000:g}k'))
        ax.set_xlabel('Physical environment steps')
    else:
        ax.set_xlabel('Learner updates')
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)


def _success_plots(root, grouped, name='success_curves.png', xfield='steps', title=None):
    import matplotlib.pyplot as plt
    tasks = [task for task in TASKS if any(key[0] == task for key in grouped)]
    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 3.5 * len(tasks) + .8), squeeze=False)
    for i, task in enumerate(tasks):
        for j, split in enumerate(('train', 'evaluation')):
            ax = axes[i, j]
            shown = []
            for key, runs in grouped.items():
                if key[0] != task:
                    continue
                get = lambda h, split=split: h.get(split, {}).get('success_rate')
                _plot_line(ax, key, runs, get, xfield=xfield, clip=(0, 1))
                shown.extend(get(h) for run in runs for h in run['history'] if _number(get(h)))
            ax.set_title(task.replace('_', ' ') + ' — ' +
                         ('training boards' if split == 'train' else 'evaluation boards'))
            upper = min(1.02, max(.12, max(shown, default=0) * 1.20 + .02))
            ax.set_ylim(-.005, upper)
            ax.set_ylabel('Success rate')
            _format_axes(ax, xfield)
    fig.suptitle(title or 'Replay freshness · measured success · mean ± seed SD\n'
                 'Faint points are individual seed measurements; fixed-task evaluation repeats its puzzle', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(root / name, dpi=170)
    plt.close(fig)


def _learner_plots(root, grouped):
    import matplotlib.pyplot as plt
    metrics = (
        ('entropy', 'Policy entropy (nats)'),
        ('pi_hat_entropy', 'Target-policy entropy (nats)'),
        ('replay_behaviour_kl', 'Replay-only behaviour → current KL'),
        ('mean_replay_age_updates', 'Replay-only age (learner updates)'),
        ('global_gradient_norm', 'Global gradient norm'),
        ('policy_kl', 'Policy KL before → after update'),
        ('success_probability_delta', 'Probability change on successful actions'),
        ('positive_success_update_fraction', 'Successful actions with probability gain'),
    )
    for task in TASKS:
        selected = {k: v for k, v in grouped.items() if k[0] == task}
        if not selected:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
        for ax, (metric, label) in zip(axes.ravel(), metrics):
            for key, runs in selected.items():
                def value(row, metric=metric):
                    m = row.get('metrics', {})
                    if metric in ('success_probability_delta', 'positive_success_update_fraction'):
                        if m.get('success_terminal_count', 0) <= 0:
                            return None
                    return m.get(metric)
                _plot_line(ax, key, runs, value, sd=False)
            ax.set_title(label, fontsize=10)
            if metric in ('entropy', 'pi_hat_entropy'):
                ax.axhline(math.log(4), color='#7c7c7c', linewidth=.8, linestyle=':')
                values = [h.get('metrics', {}).get(metric) for rs in selected.values()
                          for run in rs for h in run['history']
                          if _number(h.get('metrics', {}).get(metric))]
                if values:
                    ax.set_ylim(min(values) - max(.005, (max(values) - min(values)) * .08), math.log(4) + .005)
            if metric == 'success_probability_delta':
                ax.axhline(0, color='#7c7c7c', linewidth=.8, linestyle=':')
            if metric == 'positive_success_update_fraction':
                ax.set_ylim(-.02, 1.02)
            _format_axes(ax)
        fig.suptitle(task.replace('_', ' ') + ' · learner diagnostics\n'
                     'Interval summaries, mean across seeds with observations; no-success intervals omitted from success-action panels', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .93))
        filename = 'learner_diagnostics.png' if task == 'fixed_two' else f'learner_diagnostics_{task}.png'
        fig.savefig(root / filename, dpi=170)
        plt.close(fig)



def _freshness_plots(root, grouped):
    """Separate genuine replay drift from zero-KL fresh-slot dilution."""
    import matplotlib.pyplot as plt
    metrics = (
        ('behaviour_kl', 'Whole-batch behaviour KL'),
        ('replay_behaviour_kl', 'Replay-only behaviour KL'),
        ('forced_fresh_behaviour_kl', 'Forced-fresh behaviour KL'),
        ('current_group_count', 'Current-group trajectories per batch'),
        ('mean_replay_age_physical_steps', 'Replay age (global physical steps)'),
        ('mean_replay_age_interaction_slots', 'Replay age (collector interaction slots)'),
        ('maximum_fresh_behaviour_kl', 'Max current-collection behaviour KL'),
        ('maximum_fresh_logit_max_error', 'Max current-collection logit error'),
    )
    for task in TASKS:
        selected = {k: v for k, v in grouped.items() if k[0] == task}
        if not selected:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
        for ax, (metric, label) in zip(axes.ravel(), metrics):
            for key, runs in selected.items():
                # No forced-fresh slots exist in the uniform condition, so its
                # masked-zero metric is not an observed fresh-slot divergence.
                if metric == 'forced_fresh_behaviour_kl' and key[1] == 0:
                    continue
                get = lambda row, metric=metric: row.get('metrics', {}).get(metric)
                _plot_line(ax, key, runs, get, sd=False)
            ax.set_title(label, fontsize=10)
            _format_axes(ax)
            if metric in ('mean_replay_age_physical_steps', 'mean_replay_age_interaction_slots'):
                from matplotlib.ticker import FuncFormatter
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y / 1000:g}k'))
        fig.suptitle(task.replace('_', ' ') + ' · freshness validation and replay drift\n'
                     'Means across seeds; max-error panels use each seed’s interval maximum; replay-only excludes forced-fresh slots', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .93))
        name = 'freshness_validation.png' if task == 'fixed_two' else f'freshness_validation_{task}.png'
        fig.savefig(root / name, dpi=170)
        plt.close(fig)


def report(root='results/replay_staleness', expected_runs=18):
    root = Path(root)
    runs = _read_runs(root)
    if not runs:
        raise ValueError(f'No completed result.json files in {root}')
    grouped = _groups(runs)
    summary = _summary(grouped)
    _save(root / 'summary.json', summary)
    extended = _read_runs(root / 'extended')
    raw = _csv_rows(runs, 'primary') + _csv_rows(extended, 'extended')
    fields = list(dict.fromkeys(key for row in raw for key in row))
    with (root / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw)
    import matplotlib
    matplotlib.use('Agg')
    _success_plots(root, grouped)
    _success_plots(root, grouped, name='success_by_update.png', xfield='updates',
                   title='Replay freshness · measured success by learner update · mean ± seed SD\n'
                         'Common update 200 is reported exactly; final updates can differ slightly with reset frequency')
    _learner_plots(root, grouped)
    _freshness_plots(root, grouped)
    if extended:
        extension_groups = _groups(extended)
        _save(root / 'extensions_summary.json', _summary(extension_groups))
        _success_plots(root, extension_groups, name='extensions.png',
                       title='Curve-gated replay extensions · measured success · mean ± seed SD')
    _save(root / 'report_metadata.json', dict(
        completed_primary_runs=len(runs), completed_extension_runs=len(extended),
        primary_conditions=len(grouped), expected_primary_runs=expected_runs,
        incomplete_primary=(len(runs) != expected_runs),
        uncertainty='Between-seed sample SD; unavailable with fewer than two observed seeds',
        physical_step_plot='Checkpoint mean at mean physical x; faint dots are individual measured seed points',
        successful_action_denominator='Successful terminal transition exposures; zero-exposure intervals are omitted',
        missing_run_policy='No completed result means no measurement; missing conditions are never replaced by zeros',
        behaviour_kl_scope='Learner panels use replay-only KL excluding guaranteed fresh slots; freshness panels separately show whole-batch and forced-fresh KL',
        replay_age_units='Both learner-update lag and global physical/collector-slot age are reported; update units alone cannot compare different collection cadences',
    ))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='results/replay_staleness')
    parser.add_argument('--expected-runs', type=int, default=18)
    args = parser.parse_args()
    report(args.root, expected_runs=args.expected_runs)
