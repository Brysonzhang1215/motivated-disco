"""Frozen-checkpoint Q/Monte-Carlo calibration and native-shape policy targets.

This module never calls learner_step, an optimizer, or a gradient transform.
Five real 28-transition windows retain the exact training reset conventions.
Only the first complete episode of each stream enters the MC calibration data.
Meta-state is held at its saved checkpoint value for every target probe; returned
EMA/lifetime-state updates are discarded, so probes do not change a checkpoint.
"""
import argparse
import csv
import functools
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official, types
from disco_rl.value_fns import value_utils
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, boards_for

DISCOUNT = .997
WINDOW = 28
PROBE_BATCH = 64


def cases(checkpoint_root='/workspace/disco-replay-staleness/results/replay_staleness', seeds=(0, 1, 2)):
    """Uniform-replay checkpoints only, plus their exact seeded initial agents."""
    root = Path(checkpoint_root)
    groups = [
        ('fixed_initial', 'fixed_two', None),
        ('fixed_matched50k', 'fixed_two', root),
        ('fixed_original50k', 'fixed_two', root / 'original_cadence'),
        ('fixed_uniform200k', 'fixed_two', root / 'extended'),
        ('random_initial', 'randomized_two', None),
        ('random_matched50k', 'randomized_two', root),
    ]
    result = []
    for stage, task, directory in groups:
        for seed in seeds:
            path = directory / f'{task}__fresh0__seed{seed}' / 'policy.pkl' if directory is not None else None
            result.append(dict(name=f'{stage}__seed{seed}', stage=stage, task=task,
                               seed=int(seed), policy_path=str(path) if path else None))
    return result


def load_learner(case, agent):
    """Load trusted existing learner state or reproduce its native initialization."""
    path = Path(case['policy_path']) if case.get('policy_path') else None
    if path:
        record = json.loads((path.parent / 'result.json').read_text())
        config = record['config']
        assert record['completed']
        assert config['task'] == case['task'] and int(config['seed']) == case['seed']
        assert config['fresh_trajectories'] == 0 and config['learning_rate'] == .0003
        assert config['reward'] == 'sparse' and config['reset'] == 'explicit'
        with path.open('rb') as handle:
            learner = pickle.load(handle)  # Checkpoints created by this project.
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    else:
        _, learner_key, _, _ = jax.random.split(jax.random.PRNGKey(case['seed']), 4)
        learner = jax.jit(agent.initial_learner_state)(learner_key)
        digest = None
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(learner))
    return jax.device_put(learner), dict(checkpoint_path=str(path) if path else None,
                                       checkpoint_sha256=digest, **case)


def compact_collector(env, agent, length=WINDOW):
    """Native gap-free collector, omitting saved unused historical output heads."""
    def collect(params, actor, state, timestep, key):
        def step(carry, key):
            state, timestep, actor = carry
            record, actor = agent.actor_step(params, key, timestep, actor)
            # Same behaviour logit/reward/discount data as CompactReplay uses.
            record = record.replace(agent_outs={'logits': record.agent_outs['logits']})
            state, timestep = env.step(state, record.actions)
            return (state, timestep, actor), record
        keys = jax.random.split(key, length + 1)
        (state, timestep, actor), records = jax.lax.scan(
            step, (state, timestep, actor), keys[:-1])
        bootstrap, _ = agent.actor_step(params, keys[-1], timestep, actor)
        bootstrap = bootstrap.replace(agent_outs={'logits': bootstrap.agent_outs['logits']})
        records = jax.tree.map(lambda x, y: jnp.concatenate([x, y[None]], 0), records, bootstrap)
        return actor, state, timestep, types.ActorRollout.from_timestep(records)
    return jax.jit(collect)


def target_probe(agent, eta):
    """Return native Q/advantage/target outputs without applying any update.

    Function signature is (learner, rollout, rng). Every per-transition output
    has prefix [28,64] for native probes; scalar logged_agent_q_mean intentionally
    retains the official mean over all29 positions and all4 action heads.
    """
    decode = jax.vmap(functools.partial(value_utils.get_values_from_net_outs,
        categorical_value=True, max_abs_value=300., nonlinear_transform=True), in_axes=2, out_axes=2)
    transformed = jax.vmap(functools.partial(value_utils.value_logits_to_scalar,
        max_abs_value=300.), in_axes=2, out_axes=2)
    def probe(learner, rollout, rng):
        outputs, _ = agent.unroll_net(learner.params, {}, rollout)
        inputs = types.UpdateRuleInputs(
            observations=rollout.observations, actions=rollout.actions,
            rewards=rollout.rewards[1:], is_terminal=rollout.discounts[1:] == 0,
            behaviour_agent_out=rollout.agent_outs, agent_out=outputs, value_out=None)
        meta, _ = agent.update_rule.unroll_meta_net(
            meta_params=eta, params=learner.params, state={}, meta_state=learner.meta_state,
            rollout=inputs, hyper_params=agent.settings.hyper_params.to_dict(),
            unroll_policy_fn=agent._network.unroll, rng=rng, axis_name=None)
        q = decode(outputs['q'])
        target_q = decode(meta['target_out']['q'])
        pi = jax.nn.softmax(outputs['logits'][:-1])
        return dict(
            q_raw=q[:-1], q_transformed=transformed(outputs['q'])[:-1],
            target_q_raw=target_q[:-1], pi=pi, pi_hat=jax.nn.softmax(meta['pi']),
            pi_logits=outputs['logits'][:-1], pi_hat_logits=meta['pi'],
            v_pi=(pi*q[:-1]).sum(-1), target_v_pi=(pi*target_q[:-1]).sum(-1),
            q_target=meta['q_target'], adv=meta['adv'], normalized_adv=meta['normalized_adv'],
            q_td=meta['q_td'], normalized_q_td=meta['normalized_q_td'],
            qv_adv=meta['qv_adv'][:-1], normalized_qv_adv=meta['normalized_qv_adv'][:-1],
            actions=rollout.actions[:-1], rewards=rollout.rewards[1:],
            done=rollout.discounts[1:] == 0, valid=rollout.discounts[:-1] > 0,
            behaviour_logit_max_error=jnp.max(jnp.abs(
                outputs['logits']-rollout.agent_outs['logits'])),
            logged_agent_q_mean=meta['q_value'].mean(),
            logged_q_target_mean=meta['q_target'].mean(),
            bootstrap_q_raw=q[-1], bootstrap_target_q_raw=target_q[-1])
    return jax.jit(probe)


def take_batch(rollout, start, stop):
    return jax.tree.map(lambda x: x[:, start:stop], rollout)


def save_probe_batch(path, rollout):
    """Save a small lossless sample for controlled parent counterfactual probes."""
    x = jax.device_get(rollout)
    obs = np.asarray(x.observations['observation'])
    assert np.all((obs == 0) | (obs == 1)) and obs.dtype == np.float32
    np.savez_compressed(path, observation_bits=np.packbits(obs.reshape(obs.shape[:2]+(-1,)).astype(np.uint8), axis=-1),
        observation_shape=np.asarray(obs.shape[2:], np.int32), actions=x.actions, rewards=x.rewards,
        discounts=x.discounts, logits=x.logits)


def load_probe_batch(path):
    with np.load(path, allow_pickle=False) as archive:
        shape = tuple(map(int, archive['observation_shape']))
        bits = np.unpackbits(archive['observation_bits'], axis=-1, count=int(np.prod(shape)))
        obs = bits.reshape(bits.shape[:2]+shape).astype(np.float32)
        logits = archive['logits'].copy()
        return types.ActorRollout(observations={'observation': obs}, actions=archive['actions'].copy(),
            rewards=archive['rewards'].copy(), discounts=archive['discounts'].copy(),
            agent_outs={'logits': logits}, states={}, logits=logits)


def complete_first_episode(data, discount=DISCOUNT):
    """Add first-episode masks and complete discounted realised MC returns."""
    rewards = np.asarray(data['rewards'], np.float64)
    done = np.asarray(data['done'], bool)
    valid = np.asarray(data['valid'], bool)
    assert rewards.ndim == done.ndim == valid.ndim == 2
    assert done.any(0).all(), 'Every initial episode must reach solve or120-step timeout'
    first_done = done.argmax(0)
    assert np.all(first_done < 120), 'Initial episode cannot contain an earlier reset'
    mask = (np.arange(len(rewards))[:, None] <= first_done[None]) & valid
    assert np.all(mask.sum(0) == first_done+1)
    first_rewards = np.where(mask, rewards, 0.)
    returns = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], np.float64)
    for time in range(len(rewards)-1, -1, -1):
        carry = first_rewards[time] + discount*(1.-done[time])*carry
        returns[time] = np.where(mask[time], carry, 0.)
    total = first_rewards.sum(0)
    assert np.all(np.isclose(total, 0.) | np.isclose(total, 10.))
    success = total > 0
    assert np.all((returns[mask] >= -1e-8) & (returns[mask] <= 10.+1e-8))
    data.update(first_episode_valid=mask, mc_return=returns.astype(np.float32),
                first_done_index=first_done.astype(np.int32), first_episode_success=success,
                first_episode_external_return=total.astype(np.float32))
    return data


def _stats(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return None
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std()), median=float(np.median(x)),
                p05=float(np.quantile(x, .05)), p95=float(np.quantile(x, .95)),
                min=float(x.min()), max=float(x.max()))


def _selected(x, actions):
    return np.take_along_axis(np.asarray(x), actions[..., None], -1)[..., 0]


def summarize(data):
    """Return descriptive calibration and outcome groups, without causal claims."""
    mask = data['first_episode_valid']; actions = data['actions']
    q = data['q_raw']; chosen = _selected(q, actions)
    chosen_target_q = _selected(data['target_q_raw'], actions)
    mc = data['mc_return']; error = chosen-mc
    p = _selected(data['pi'], actions); phat = _selected(data['pi_hat'], actions)
    lift = np.log(np.maximum(phat, 1e-30))-np.log(np.maximum(p, 1e-30))
    logpi = np.log(np.maximum(data['pi'], 1e-30))
    loghat = np.log(np.maximum(data['pi_hat'], 1e-30))
    policy_entropy = -(data['pi']*logpi).sum(-1)
    target_entropy = -(data['pi_hat']*loghat).sum(-1)
    target_kl = (data['pi_hat']*(loghat-logpi)).sum(-1)
    chosen_transformed = _selected(data['q_transformed'], actions)
    rank = 1+(q > chosen[..., None]).sum(-1)
    target_rank = 1+(data['pi_hat'] > phat[..., None]).sum(-1)
    qgreedy = chosen >= q.max(-1)-1e-6
    pi_greedy = phat >= data['pi_hat'].max(-1)-1e-7
    success = data['first_episode_success']
    terminal = mask & data['done']
    groups = dict(all=mask, successful_trajectory_transitions=mask & success[None],
                  unsuccessful_trajectory_transitions=mask & ~success[None],
                  solving_actions=terminal & success[None], timeout_actions=terminal & ~success[None])
    result = {}
    for name, take in groups.items():
        if not take.any():
            result[name] = dict(transitions=0)
            continue
        result[name] = dict(transitions=int(take.sum()), q_chosen=_stats(chosen[take]),
            q_transformed_chosen=_stats(chosen_transformed[take]),
            target_q_chosen=_stats(chosen_target_q[take]), v_pi=_stats(data['v_pi'][take]),
            target_v_pi=_stats(data['target_v_pi'][take]), mc_return=_stats(mc[take]),
            q_minus_mc=_stats(error[take]), absolute_q_error=_stats(np.abs(error[take])),
            target_q_minus_mc=_stats((chosen_target_q-mc)[take]),
            fraction_chosen_q_above_10=float(np.mean(chosen[take] > 10.)),
            fraction_any_action_q_above_10=float(np.mean(q[take].max(-1) > 10.)),
            q_target=_stats(data['q_target'][take]), advantage=_stats(data['adv'][take]),
            normalized_advantage=_stats(data['normalized_adv'][take]),
            qv_advantage_chosen=_stats(_selected(data['qv_adv'], actions)[take]),
            fraction_negative_advantage=float(np.mean(data['adv'][take] < 0)),
            target_chosen_probability=_stats(phat[take]), chosen_probability=_stats(p[take]),
            target_logp_lift=_stats(lift[take]),
            policy_entropy=_stats(policy_entropy[take]), target_policy_entropy=_stats(target_entropy[take]),
            target_to_current_policy_kl=_stats(target_kl[take]),
            fraction_target_increases_chosen_probability=float(np.mean(phat[take] > p[take])),
            chosen_q_rank=_stats(rank[take]), chosen_target_policy_rank=_stats(target_rank[take]),
            fraction_chosen_q_greedy=float(np.mean(qgreedy[take])),
            fraction_chosen_target_policy_greedy=float(np.mean(pi_greedy[take])))
    terminal_error = np.abs(data['q_target'][terminal]-data['rewards'][terminal])
    initial_actions = []
    for action in range(4):
        selected = actions[0] == action
        initial_actions.append(dict(action=action, episodes=int(selected.sum()),
            predicted_q=_stats(q[0, selected, action]), realised_return=_stats(mc[0, selected])))
    per_episode = []
    for b in range(mask.shape[1]):
        take = mask[:, b]
        per_episode.append(dict(episode=b, success=bool(success[b]), length=int(take.sum()),
            external_return=float(data['first_episode_external_return'][b]), mc_start=float(mc[0, b]),
            predicted_v_start=float(data['v_pi'][0, b]), predicted_q_first_action=float(chosen[0, b]),
            mean_taken_q=float(chosen[take, b].mean()), mean_mc=float(mc[take, b].mean()),
            mean_q_error=float(error[take, b].mean()), mean_absolute_q_error=float(np.abs(error[take, b]).mean()),
            mean_target_logp_lift=float(lift[take, b].mean())))
    result.update(episodes=int(mask.shape[1]), successful_episodes=int(success.sum()),
        success_rate=float(success.mean()), initial_state_v_pi=_stats(data['v_pi'][0]),
        initial_discounted_mc=_stats(mc[0]), initial_action_cohorts=initial_actions,
        episode_weighted_mean_q_error=float(np.mean([x['mean_q_error'] for x in per_episode])),
        max_terminal_retrace_target_minus_reward=float(terminal_error.max()),
        logged_unmasked_agent_q_mean=float(np.mean(data['logged_agent_q_mean'])),
        frozen_policy_behaviour_logit_max_error=(float(np.max(data['behaviour_logit_max_error']))
            if 'behaviour_logit_max_error' in data else None),
        valid_first_episode_all_action_q_mean=float(q[mask].mean()),
        outcome_group_caveat='Success/failure groups condition on realised outcomes; their means alone are not unbiased per-state Q-calibration comparisons.',
        independence_caveat='Transitions are correlated within episodes; these are descriptive results for one checkpoint, not independent training-seed replications.')
    return result, per_episode


def probe_case(case, agent, learner, env, episodes, out, collect=None, probe=None, eta=None):
    """Collect frozen-policy data and write one case's numeric evidence."""
    assert episodes % PROBE_BATCH == 0
    out = Path(out)/case['name'];out.mkdir(parents=True, exist_ok=True)
    if eta is None:eta=load_disco103()
    if collect is None:collect=compact_collector(env, agent)
    if probe is None:probe=target_probe(agent, eta)
    # This bank is separate from prior learning-curve/frozen-policy evaluations,
    # and paired across checkpoint stages within a task and training seed.
    key, env_key, actor_key = jax.random.split(jax.random.PRNGKey(740000+case['seed']), 3)
    ids = jnp.arange(episodes) % len(env.levels.fixed)
    state, timestep = jax.jit(env.reset_ids)(env_key, ids)
    actor = agent.initial_actor_state(actor_key)
    windows=[];saved_success=False;saved_plain=False
    for window in range(5):
        key, collection_key = jax.random.split(key)
        actor,state,timestep,rollout=collect(learner.params,actor,state,timestep,collection_key)
        # All frame data can now live on the host; no unused historical Q/y/z
        # copies were retained by the actor. Block probes retain native64 size.
        rollout=jax.device_get(rollout)
        blocks=[]
        for start in range(0, episodes, PROBE_BATCH):
            block=take_batch(rollout,start,start+PROBE_BATCH)
            result=jax.device_get(probe(learner,block,jax.random.fold_in(key,start)))
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(result))
            assert result['q_raw'].shape == (WINDOW, PROBE_BATCH, 4)
            assert result['q_target'].shape == (WINDOW, PROBE_BATCH)
            if not saved_plain:
                save_probe_batch(out/'sample_batch.npz',block);saved_plain=True
            if not saved_success and np.any((result['rewards']>0)&result['done']&result['valid']):
                save_probe_batch(out/'sample_success_batch.npz',block);saved_success=True
            blocks.append(result)
        combined={}
        for name in blocks[0]:
            if np.asarray(blocks[0][name]).ndim==0:
                combined[name]=np.asarray([b[name] for b in blocks])
            elif name in ('bootstrap_q_raw','bootstrap_target_q_raw'):
                combined[name]=np.concatenate([b[name] for b in blocks],axis=0)
            else:
                combined[name]=np.concatenate([b[name] for b in blocks],axis=1)
        windows.append(combined)
    data={}
    for name in windows[0]:
        if name in ('logged_agent_q_mean','logged_q_target_mean','behaviour_logit_max_error','bootstrap_q_raw','bootstrap_target_q_raw'):
            data[name]=np.stack([w[name] for w in windows])
        else:data[name]=np.concatenate([w[name] for w in windows],axis=0)
    data=complete_first_episode(data)
    summary,episodes_rows=summarize(data)
    summary.update(case=case, collection_episodes=episodes, actor_windows=5, window_transitions=28,
        target_probe_batch=64, discount=DISCOUNT,
        meta_state_handling='Saved checkpoint meta-state held fixed for every28x64 target evaluation; returned state discarded',
        observation_handling='Native training observations, including reset observation at LAST and explicit nonphysical reset transition',
        optimizer_steps_taken=0, saved_success_batch=saved_success)
    np.savez_compressed(out/'trajectories.npz',**data)
    save(out/'summary.json',summary)
    save(out/'episodes.json',episodes_rows)
    with (out/'episodes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(episodes_rows[0]));writer.writeheader();writer.writerows(episodes_rows)
    return summary


def run(out='results/q_audit',checkpoint_root='/workspace/disco-replay-staleness/results/replay_staleness',
        episodes=512,selected_cases=None,seeds=(0,1,2)):
    assert episodes >= PROBE_BATCH and episodes % PROBE_BATCH==0
    eta=load_disco103();before_hash=weight_sha256();runners={};reports=[]
    requested=cases(checkpoint_root,seeds)
    if selected_cases:
        requested=[c for c in requested if c['stage'] in selected_cases or c['name'] in selected_cases]
        assert requested,selected_cases
    for case in requested:
        path=Path(out)/case['name']
        if (path/'summary.json').exists():
            report=json.loads((path/'summary.json').read_text())
            assert report['collection_episodes']==episodes and report['case']['stage']==case['stage']
            reports.append(report);continue
        task=case['task']
        if task not in runners:
            train,validation,n=boards_for(task)
            boards=validation if task=='randomized_two' else train
            env=DiagnosticEnv(boards,episodes,num_boxes=n,reward_mode='sparse',reset_mode='explicit')
            agent=build_agent(env,{'learning_rate':.0003})
            assert agent.settings.to_dict()==official.get_settings_disco().to_dict()
            runners[task]=(env,agent,compact_collector(env,agent),target_probe(agent,eta))
        env,agent,collect,probe=runners[task]
        learner,provenance=load_learner(case,agent)
        report=probe_case(case,agent,learner,env,episodes,out,collect,probe,eta)
        report['provenance']=provenance;report['weights_sha256']=before_hash
        save(path/'summary.json',report);reports.append(report)
        print('Q_MC',case['name'],'solves',report['successful_episodes'],'/',episodes,
            'q',report['all']['q_chosen']['mean'],'mc',report['all']['mc_return']['mean'],
            'frac_q_gt10',report['all']['fraction_chosen_q_above_10'],
            'terminal_target_error',report['max_terminal_retrace_target_minus_reward'],flush=True)
        assert weight_sha256()==before_hash
    save(Path(out)/'trajectory_summary.json',reports)
    return reports


def resummarize(out='results/q_audit'):
    """Rebuild summaries from saved arrays, with no environment/model calls."""
    root = Path(out)
    reports = []
    for path in sorted(root.glob('*__seed*/trajectories.npz')):
        summary_path = path.parent/'summary.json'
        previous = json.loads(summary_path.read_text())
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        if 'first_episode_valid' not in data:
            complete_first_episode(data)
        summary, episode_rows = summarize(data)
        # Older versions used this group name; successful_episodes itself is
        # the established count API and is deliberately retained as an int.
        previous.pop('unsuccessful_episodes', None)
        previous.update(summary)
        previous['summary_recomputed_from_saved_arrays'] = True
        previous['resummarization_environment_steps'] = 0
        previous['resummarization_model_calls'] = 0
        save(summary_path, previous)
        save(path.parent/'episodes.json', episode_rows)
        with (path.parent/'episodes.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(episode_rows[0]))
            writer.writeheader(); writer.writerows(episode_rows)
        reports.append(previous)
        print('Q_RESUMMARIZED', previous['case']['name'],
              previous['successful_episodes'], '/', previous['episodes'], flush=True)
    assert reports, f'No saved trajectory arrays found under {root}'
    save(root/'trajectory_summary.json', reports)
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='results/q_audit')
    parser.add_argument('--checkpoint-root',default='/workspace/disco-replay-staleness/results/replay_staleness')
    parser.add_argument('--episodes',type=int,default=512);parser.add_argument('--cases',nargs='+');parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--resummarize', action='store_true')
    args=parser.parse_args()
    if args.resummarize:resummarize(args.out)
    else:run(args.out,args.checkpoint_root,args.episodes,args.cases,args.seeds)
