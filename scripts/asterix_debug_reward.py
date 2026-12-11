"""Replay-only diagnostics for a saved Asterix reward network on Runpod."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types

from disco_experiments.asterix_intrinsic import history_network, tree_digest
from disco_experiments.asterix_train import build
from disco_experiments.intrinsic import zero_memory


def read_checkpoint(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def summary(values):
    x = np.concatenate(values).astype(np.float64)
    assert x.size and np.isfinite(x).all()
    return dict(count=x.size, mean=float(x.mean()), std=float(x.std()),
                min=float(x.min()), max=float(x.max()))


def sliced(trajectory, start, end=None):
    return jax.tree.map(lambda x: x[start:end], trajectory)


def target_fn(agent):
    """The production Disco103 target forward pass before the learner optimizer."""
    @jax.jit
    def targets(learner, rule, trajectory, rewards):
        state = trajectory.first_state(time_axis=0)
        outputs, _ = agent.unroll_net(learner.params, state, trajectory)
        inputs = types.UpdateRuleInputs(observations=trajectory.observations,
            actions=trajectory.actions, rewards=rewards, is_terminal=trajectory.discounts[1:] == 0,
            behaviour_agent_out=trajectory.agent_outs, agent_out=outputs, value_out=None)
        result, _ = agent.update_rule.unroll_meta_net(rule, learner.params, state, learner.meta_state,
            inputs, agent.settings.hyper_params.to_dict(), agent._network.unroll,
            jax.random.PRNGKey(0), axis_name=None)
        return jax.nn.softmax(result['pi']), result['q_target']
    return targets


def diagnose(early_path, late_path, meta_path, *, compare_mean=False):
    device = jax.devices()[0]
    assert device.platform == 'gpu' and '4090' in device.device_kind
    late = read_checkpoint(late_path)
    meta = read_checkpoint(meta_path) if meta_path else late
    early = read_checkpoint(early_path)
    config = meta['manifest']['config']
    life, models = late['life'], late['models']
    replay, width, burn = life['replay'], config['hidden_size'], config['replay_burn_in']
    assert tree_digest(late['models'].rule.params) == tree_digest(meta['initial_models'].rule.params)
    assert replay.size == replay.capacity
    assert replay.observation_shape == (10, 10, 4)
    assert 2 * burn + 1 == replay.data['actions'].shape[1]
    weights = {name: jax.device_put(model.reward.params) for name, model in
               [('initial', meta['initial_models']), ('early', early['models']), ('late', models)]}
    head = weights['late']['intrinsic_reward']
    net = history_network(width, 6)
    forward = jax.jit(net.apply)
    constant_mean = None
    if compare_mean:
        total_reward, count = 0., 0
        for start in range(0, replay.size, 16):
            indices = np.arange(start, min(start + 16, replay.size))
            data, memory = jax.device_put(replay.sample_indices(indices))
            active = data.discounts[:-1] > 0
            generated, _ = forward(weights['late'], data, memory, active)
            valid = np.asarray(generated[burn:])[np.asarray(active[burn:])]
            total_reward += valid.sum(dtype=np.float64)
            count += valid.size
        constant_mean = float(total_reward / count)
    targets = target_fn(build(life['env'], config))
    learner, rule = jax.device_put((life['state'].learner, models.rule.params))
    samples = {}
    paired_logits = {'game_point': [], 'terminal': []}

    def add(name, values):
        samples.setdefault(name, []).append(np.asarray(values).reshape(-1))

    def one_step(transition, memory, active):
        r, after = forward(weights['late'], transition, memory, active)
        z = np.asarray(after.hidden @ head['w'] + head['b'])[:, 0]
        keep = np.asarray(active[0])
        observed = np.asarray(r[0])[keep]
        raw = z[keep].astype(np.float64)
        np.testing.assert_allclose(np.tanh(raw), observed, rtol=0, atol=8e-7)
        return observed, raw

    for start in range(0, replay.size, 16):
        indices = np.arange(start, min(start+16, replay.size))
        data, memory = jax.device_put(replay.sample_indices(indices))
        active = data.discounts[:-1] > 0
        valid = np.asarray(active[burn:])
        reward = np.asarray(data.rewards[burn+1:])
        terminal = np.asarray(data.discounts[burn+1:] == 0)
        cold = zero_memory(len(indices), width)
        for name, params in weights.items():
            r, _ = forward(params, data, cold, active)
            all_rewards = np.asarray(r)
            add(name+'_cold_first', all_rewards[0][np.asarray(active[0])])
            add(name+'_cold_move28', all_rewards[burn-1][np.asarray(active[burn-1])])
            add(name+'_cold_learning', all_rewards[burn:][valid])

        generated, _ = forward(weights['late'], data, memory, active)
        dense = np.asarray(generated[burn:])
        add('warm_learning', dense[valid])
        for name, select in [('ordinary', ~terminal & (reward == 0)),
                             ('treasure', ~terminal & (reward > 0)), ('death', terminal)]:
            add(name, dense[valid & select])
        first = sliced(data, burn, burn+2)
        before = forward(weights['late'], sliced(data, 0, burn+1), memory, active[:burn])[1]
        one_active = active[burn:burn+1]
        r, z = one_step(first, before, one_active)
        add('warm_logit', z)
        add('warm_hidden_contribution', z - float(np.asarray(head['b']).item()))
        add('warm_tanh_slope', 1 - np.tanh(z)**2)
        np.testing.assert_allclose(r, dense[0][valid[0]], rtol=0, atol=8e-7)
        for label, field, base in [('game_point', 'rewards', first.rewards),
                                   ('terminal', 'discounts', first.discounts)]:
            variants = [first.replace(**{field: base.at[1].set(jnp.asarray(v, dtype=base.dtype))})
                        for v in (0, 1)]
            if field == 'discounts':
                variants.reverse()  # terminal minus continuing
            (r0, z0), (r1, z1) = [one_step(v, before, one_active) for v in variants]
            add(label+'_input_output_abs_delta', np.abs(r1-r0))
            add(label+'_input_logit_abs_delta', np.abs(z1-z0))
            paired_logits[label].append((z0, z1))
        moves = [one_step(first.replace(actions=first.actions.at[0].set(a)), before, one_active)
                 for a in range(6)]
        add('action_input_output_range', np.ptp([x[0] for x in moves], axis=0))
        add('action_input_logit_range', np.ptp([x[1] for x in moves], axis=0))

        chunk = sliced(data, burn)
        rewards = generated[burn:]
        pi, q = jax.device_get(targets(learner, rule, chunk, rewards))
        replacements = [('constant_one', jnp.where(active[burn:], 1., 0.)),
                        ('game_reward', chunk.rewards[1:])]
        if compare_mean:
            replacements.append(('constant_mean', jnp.where(active[burn:], constant_mean, 0.)))
        for name, replacement in replacements:
            pi2, q2 = jax.device_get(targets(learner, rule, chunk, replacement))
            add(name+'_policy_target_tv', .5*np.abs(pi-pi2).sum(axis=-1)[valid])
            add(name+'_policy_target_argmax_changed', (pi.argmax(-1) != pi2.argmax(-1))[valid])
            add(name+'_q_target_abs_delta', np.abs(q-q2)[valid])

    stats = {k: summary(v) for k, v in samples.items()}
    if compare_mean:
        np.testing.assert_allclose(constant_mean, stats['warm_learning']['mean'], atol=1e-12, rtol=0)
    assert sum(stats[k]['count'] for k in ('ordinary','treasure','death')) == stats['warm_learning']['count']
    # Remove one common offset only in this output calculation. A monotone
    # transform can recover the size of a difference, but preserves its sign.
    center = stats['warm_logit']['mean']
    centered = {'subtracted_logit': center}
    for name, pairs in paired_logits.items():
        off, on = (np.concatenate(items) for items in zip(*pairs, strict=True))
        delta = np.tanh(on-center) - np.tanh(off-center)
        centered[name] = dict(absolute_reward_change=summary([np.abs(delta)]),
                              signed_reward_change=summary([delta]),
                              fraction_positive=float(np.mean(on > off)))
    same = [row for row in meta['history'] if row['lifetime'] == 0]
    scores = [dict(steps=row['physical_steps'], episodes=row['evaluation']['episodes'],
                   mean_score=row['evaluation']['mean_return'], mean_length=row['evaluation']['mean_length'],
                   score_vs_episode_length_pearson=float(np.corrcoef(row['evaluation']['lengths'],
                       row['evaluation']['returns'])[0, 1])) for row in same]
    return dict(device=device.device_kind, mean_matched_constant=constant_mean,
                early_steps=int(early['life']['env'].steps),
                physical_steps=int(life['env'].steps), replay_sequences=replay.size,
                steps_advanced=0, optimizer_updates_applied=0, reward_digest=tree_digest(models.reward.params),
                frozen_rule_verified=True, rule_sha256=meta['manifest']['rule_sha256'],
                output_bias=float(np.asarray(head['b']).item()), stats=stats, development=scores,
                centered_output_probe=centered,
                method='Same saved transitions and learner for every target comparison. Input perturbations hold '
                       'observations and incoming memory fixed at one step per replay chunk.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('early', 'late', 'output'):
        parser.add_argument('--'+option, required=True, type=Path)
    parser.add_argument('--metadata-checkpoint', type=Path)
    parser.add_argument('--compare-mean', action='store_true')
    args = parser.parse_args()
    result = diagnose(args.early, args.late, args.metadata_checkpoint, compare_mean=args.compare_mean)
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    partial = args.output.with_suffix('.partial')
    partial.write_text(payload)
    partial.replace(args.output)
    print(json.dumps({k: result[k] for k in ('physical_steps','replay_sequences','steps_advanced')}))
