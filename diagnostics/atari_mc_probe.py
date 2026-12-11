"""Complete-return calibration of saved frozen Atari traces; NumPy only.

No model calls, gradients, environment steps, training, or checkpoint writes.
Native target batches are aligned against their exact completed episode traces.
Confidence intervals resample whole episodes, never individual transitions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

GAMMA = .997


def save(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def stats(value):
    x = np.asarray(value, np.float64)
    assert np.isfinite(x).all()
    if not x.size:return None
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std()),
        median=float(np.median(x)), p05=float(np.quantile(x, .05)),
        p95=float(np.quantile(x, .95)), minimum=float(x.min()), maximum=float(x.max()))


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name:archive[name].copy() for name in archive.files}


def complete_returns(trace, lengths, total_returns, gamma=GAMMA):
    reward = np.asarray(trace['rewards'], np.float64)
    active = np.asarray(trace['active'], bool)
    lengths = np.asarray(lengths, np.int64)
    assert reward.shape == active.shape == trace['actions'].shape
    assert reward.ndim == 2 and lengths.shape == (reward.shape[1],)
    assert np.all(lengths > 0) and np.all(lengths <= len(reward))
    expected_active = np.arange(len(reward))[:, None] < lengths[None]
    np.testing.assert_array_equal(active, expected_active)
    np.testing.assert_array_equal(active.sum(0), lengths)
    np.testing.assert_array_equal(reward[~active], np.zeros((~active).sum()))
    np.testing.assert_allclose(reward.sum(0), total_returns, rtol=0, atol=1e-6)
    returns = np.zeros_like(reward)
    carry = np.zeros(reward.shape[1], np.float64)
    for time in range(len(reward)-1, -1, -1):
        carry = np.where(active[time], reward[time] + gamma*carry, 0.)
        returns[time] = carry
    episode = np.arange(reward.shape[1])
    np.testing.assert_allclose(returns[lengths-1, episode], reward[lengths-1, episode], rtol=0, atol=1e-8)
    return returns


def clustered_bias(error, valid, seed=83341, replicates=20000):
    """Transition-weighted estimate, with whole-episode bootstrap clusters."""
    valid = np.asarray(valid, bool)
    count = valid.sum(0)
    sums = np.where(valid, error, 0.).sum(0)
    selected = count > 0
    if not selected.any():return None
    sums = sums[selected];count = count[selected]
    episode_means = sums/count
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(count), size=(replicates, len(count)))
    transition_means = sums[ids].sum(1)/count[ids].sum(1)
    weighted_ci = np.quantile(transition_means, [.025, .975]).tolist()
    episode_ci = np.quantile(episode_means[ids].mean(1), [.025, .975]).tolist()
    return dict(episode_clusters=int(len(count)), transitions=int(count.sum()),
        transition_weighted_bias=float(sums.sum()/count.sum()),
        transition_weighted_bias_bootstrap_95_ci=weighted_ci,
        episode_weighted_mean_bias=float(episode_means.mean()),
        episode_weighted_bias_bootstrap_95_ci=episode_ci,
        bootstrap_replicates=replicates,
        caveat='Whole frozen evaluation episodes are resampled. These intervals quantify Monte Carlo calibration uncertainty for one checkpoint, not independent training-seed replication.')


def summarize_group(data, mc, valid):
    if not valid.any():return dict(transitions=0, episode_clusters=0)
    q = np.asarray(data['selected_q'], np.float64)
    error = q-mc
    result = dict(transitions=int(valid.sum()),
        episode_clusters=int(valid.any(0).sum()),
        selected_q=stats(q[valid]), mc_return=stats(mc[valid]),
        q_minus_mc=stats(error[valid]), absolute_q_error=stats(np.abs(error[valid])),
        clustered_bias=clustered_bias(error, valid))
    for name in ('selected_target_q', 'q_target', 'adv', 'normalized_adv', 'selected_target_logp_lift'):
        if name in data:result[name] = stats(np.asarray(data[name])[valid])
    if 'q_target' in data:
        result['retrace_target_minus_mc'] = stats((np.asarray(data['q_target'])-mc)[valid])
    return result


def probe_case(root, seed, label):
    folder = root/'frozen'/f'trained_seed{seed}__rng{seed}'
    trace_path = folder/'episode_trace.npz'
    batch_path = root/'targets'/f'seed{seed}__{label}.npz'
    if not trace_path.exists() or not batch_path.exists():return None
    summary = json.loads((folder/'summary.json').read_text())
    assert summary['optimizer_steps_taken'] == 0 and summary['truncated_episodes'] == 0
    trace = load_arrays(trace_path);data = load_arrays(batch_path)
    all_mc = complete_returns(trace, summary['lengths'], summary['returns'])
    offset = 0 if label == 'native_batch' else int(summary['first_reward_window']['first_origin_time'])
    time, batch = data['actions'].shape
    assert batch == len(summary['lengths']) == 64 and time == 28
    section = slice(offset, offset+time)
    assert offset+time <= len(trace['actions'])
    for name in ('actions', 'rewards'):
        np.testing.assert_array_equal(data[name], trace[name][section], err_msg=name+' alignment')
    np.testing.assert_array_equal(data['valid'], trace['active'][section], err_msg='origin-valid alignment')
    expected_done = (np.arange(offset, offset+time)[:, None]+1 == np.asarray(summary['lengths'])[None])
    np.testing.assert_array_equal(data['done'], expected_done, err_msg='terminal alignment')
    selected = np.take_along_axis(data['q_raw'], data['actions'][..., None], axis=-1)[..., 0]
    np.testing.assert_allclose(data['selected_q'], selected, atol=1e-6, rtol=1e-6)
    mc = all_mc[section];valid = data['valid'].astype(bool)
    reward = data['rewards']
    result = dict(training_seed=seed, batch=label, trace_case=summary['case'],
        first_origin_time=offset, discount=GAMMA, trajectories=batch,
        full_episode_lengths=stats(summary['lengths']),
        full_episode_external_returns=stats(summary['returns']),
        full_episode_discounted_initial_returns=stats(all_mc[0]),
        exact_alignment_checks_passed=True, optimizer_steps_taken=0,
        environment_steps_taken=0,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (trace_path,batch_path)},
        groups={name:summarize_group(data, mc, take) for name,take in (
            ('all_valid',valid), ('positive_immediate_reward',valid & (reward>0)),
            ('zero_immediate_reward',valid & (reward==0)))},
        conditional_caveat='Immediate-reward cohorts condition on observed outcomes and do not establish causal action ranking. Sparse reward-cohort cluster counts may be too small for reliable intervals.',
        return_bound_caveat='Atari supplies repeated native rewards; the sparse Sokoban upper bound+10 does not apply. A positive Q−MC error is an estimate with sampling uncertainty, not proof that a valid return bound was violated.')
    if offset == 0:
        v = (np.asarray(data['q_raw'][0], np.float64)*data['pi'][0]).sum(-1)
        target_v = (np.asarray(data['target_q_raw'][0], np.float64)*data['pi'][0]).sum(-1)
        initial_error = v-all_mc[0]
        result['initial_state'] = dict(policy_weighted_online_v=stats(v),
            policy_weighted_target_v=stats(target_v), discounted_complete_mc=stats(all_mc[0]),
            v_minus_mc=stats(initial_error),
            clustered_bias=clustered_bias(initial_error[None], np.ones((1,batch),bool)),
            selected_q=stats(data['selected_q'][0]),
            q_by_action_mean=np.asarray(data['q_raw'][0]).mean(0).astype(float).tolist(),
            policy_mean=np.asarray(data['pi'][0]).mean(0).astype(float).tolist())
    destination=root/'mc';destination.mkdir(parents=True,exist_ok=True)
    save(destination/f'seed{seed}__{label}.json',result)
    np.savez_compressed(destination/f'seed{seed}__{label}.npz', mc_return=mc,
        q_minus_mc=data['selected_q']-mc, selected_q=data['selected_q'],
        valid=valid, actions=data['actions'], rewards=data['rewards'])
    return result


def run(root='results/atari_investigation'):
    root=Path(root);records=[]
    for seed in range(3):
        for label in ('native_batch','native_reward_batch'):
            result=probe_case(root,seed,label)
            if result is None:continue
            records.append(result);a=result['groups']['all_valid']
            print('MC_CALIBRATION',seed,label,'offset',result['first_origin_time'],
                'Q',a['selected_q']['mean'],'MC',a['mc_return']['mean'],
                'bias',a['clustered_bias']['transition_weighted_bias'],
                'CI',a['clustered_bias']['transition_weighted_bias_bootstrap_95_ci'])
    output=dict(discount=GAMMA, completed_batches=len(records), records=records,
        no_new_inference_or_training=True,
        note='NumPy postprocessing of complete saved frozen episodes. Native and reward windows overlap and are not independent replications.')
    save(root/'mc'/'summary.json',output)
    lines=['# Atari complete-return calibration', '',
        'Frozen complete episodes, gamma=.997. All actions/rewards/valid flags are checked against their exact original traces. No model calls, new environment steps, optimizer updates or checkpoint mutations.', '',
        '| Seed | Window origin | Taken Q | Complete MC | Q−MC | Episode-cluster 95% CI |',
        '|---|---:|---:|---:|---:|---|']
    for r in records:
        a=r['groups']['all_valid'];c=a['clustered_bias'];ci=c['transition_weighted_bias_bootstrap_95_ci']
        lines.append(f"| {r['training_seed']} | {r['first_origin_time']} | {a['selected_q']['mean']:.3f} | {a['mc_return']['mean']:.3f} | {c['transition_weighted_bias']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |")
    lines += ['', 'The two native28-transition windows overlap. Their confidence intervals resample64 whole frozen evaluation episodes, not1792 independent transitions, and do not establish training-seed replication. Atari has repeated native rewards; +10 is not a return bound here. Outcome-conditioned immediate-reward comparisons in JSON are descriptive and may contain few rewarded episodes.']
    save_path=root/'mc'/'REPORT.md';save_path.write_text('\n'.join(lines)+'\n')
    return output


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='results/atari_investigation')
    args=parser.parse_args();run(args.root)
