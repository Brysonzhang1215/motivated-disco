"""Read-only same-state Q(s,a) calibration and policy-target probes.

Each physical state is reached by a real prefix on the unchanged fixed puzzle.
The first action is stratified uniformly across all four actions; its stored
behavior logits are zero, correctly identifying that intervention as uniform
behavior rather than a sample from the checkpoint policy. Continuations sample
that frozen policy. No parameters, optimizer state, meta-memory or files holding
training checkpoints are updated.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types, agent as official
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.q_trajectories import cases, load_learner, target_probe

DISCOUNT = .997
PREFIX_STATES = (
    ('initial', ()),
    ('first_box_placed', (1,)),
    ('ready_to_solve', (1, 3, 2, 2)),
)
ACTION_NAMES = ('up', 'right', 'down', 'left')


def branch_collector(env, agent, length=28):
    """Native T+1 rollouts, optionally forcing only the first real action."""
    def collect(params, actor, state, timestep, key, first_actions, force_first):
        def step(carry, inputs):
            state, timestep, actor = carry
            index, rng = inputs
            record, actor = agent.actor_step(params, rng, timestep, actor)
            force = force_first & (index == 0)
            actions = jnp.where(force, first_actions, record.actions)
            behavior_logits = jnp.where(force, jnp.zeros_like(record.logits), record.logits)
            record = record.replace(actions=actions, agent_outs={'logits': behavior_logits},
                                    logits=behavior_logits)
            state, timestep = env.step(state, actions)
            return (state, timestep, actor), record
        keys = jax.random.split(key, length + 1)
        (state, timestep, actor), records = jax.lax.scan(
            step, (state, timestep, actor), (jnp.arange(length), keys[:-1]))
        bootstrap, _ = agent.actor_step(params, keys[-1], timestep, actor)
        bootstrap = bootstrap.replace(agent_outs={'logits': bootstrap.logits})
        records = jax.tree.map(lambda a, b: jnp.concatenate([a, b[None]], axis=0), records, bootstrap)
        return actor, state, timestep, types.ActorRollout.from_timestep(records)
    return jax.jit(collect)


def first_episode_returns(rewards, done, discount=DISCOUNT):
    """Complete returns until the first LAST, excluding all later episodes."""
    rewards = np.asarray(rewards, np.float64)
    done = np.asarray(done, bool)
    if rewards.shape != done.shape or rewards.ndim != 2:
        raise ValueError('Expected matching [time, batch] rewards and terminal flags')
    if not np.all(done.any(axis=0)):
        raise AssertionError('At least one first episode was not observed to completion')
    ending = np.argmax(done, axis=0)
    valid = np.arange(len(rewards))[:, None] <= ending[None]
    returns = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], np.float64)
    for t in range(len(rewards) - 1, -1, -1):
        carry = np.where(valid[t], rewards[t] + discount * (~done[t]) * carry, 0.)
        returns[t] = carry
    first_return = returns[0]
    assert np.all(first_return >= -1e-8) and np.all(first_return <= 10. + 1e-8)
    return first_return, ending, valid, returns


def _mean_se(array):
    array = np.asarray(array, np.float64)
    return float(array.mean()), float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else None


def _gather_selected(array, actions):
    return np.take_along_axis(np.asarray(array), np.asarray(actions)[..., None], axis=-1)[..., 0]


def run(out='results/q_audit', repeats=128,
        checkpoint_root='/workspace/disco-replay-staleness/results/replay_staleness',
        selected_cases=None, seeds=(0, 1, 2)):
    if repeats < 1 or (4 * repeats) % 64:
        raise ValueError('Four action arms must make a positive multiple of batch64')
    output = Path(out) / 'branches'
    output.mkdir(parents=True, exist_ok=True)
    batch = 4 * repeats
    env = DiagnosticEnv(fixed_board(2), batch, num_boxes=2,
                        reward_mode='sparse', reset_mode='explicit')
    agent = build_agent(env, {'learning_rate': .0003})
    assert agent.settings.to_dict() == official.get_settings_disco().to_dict()
    eta = load_disco103()
    frozen_weight_hash = weight_sha256()
    collect = branch_collector(env, agent)
    probe = target_probe(agent, eta)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    # Interleaving gives every native batch64 exactly 16 streams/action. This
    # keeps the meta-network's batch-pooled statistics balanced across arms.
    first_actions = np.tile(np.arange(4, dtype=np.int32), repeats)
    first_actions_device = jnp.asarray(first_actions)
    all_summaries = []
    for case in cases(checkpoint_root, seeds):
        if case['task'] != 'fixed_two':
            continue
        if selected_cases and case['stage'] not in selected_cases and case['name'] not in selected_cases:
            continue
        directory = output / case['name']
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / 'summary.json').exists():
            previous = json.loads((directory / 'summary.json').read_text())
            assert previous['repeats_per_action'] == repeats
            all_summaries.append(previous)
            continue
        learner, provenance = load_learner(case, agent)
        seed = int(case['seed'])
        state_summaries = []
        for state_index, (state_name, prefix) in enumerate(PREFIX_STATES):
            key = jax.random.fold_in(jax.random.PRNGKey(950000 + seed), state_index)
            key, reset_key, actor_key = jax.random.split(key, 3)
            state, timestep = reset(reset_key)
            for action in prefix:
                state, timestep = step(state, jnp.full(batch, action, jnp.int32))
            assert not np.any(np.asarray(state.last)), 'Diagnostic prefix ended the puzzle'
            actor = agent.initial_actor_state(actor_key)
            first_rollout = None
            rewards = []
            dones = []
            for window in range(5):
                key, collect_key = jax.random.split(key)
                actor, state, timestep, rollout = collect(
                    learner.params, actor, state, timestep, collect_key,
                    first_actions_device, jnp.array(window == 0))
                if first_rollout is None:
                    first_rollout = rollout
                rewards.append(np.asarray(rollout.rewards[1:]))
                dones.append(np.asarray(rollout.discounts[1:]) == 0)
            reward = np.concatenate(rewards, axis=0)
            done = np.concatenate(dones, axis=0)
            mc, ending, valid, _ = first_episode_returns(reward, done)
            episode_reward = (reward * valid).sum(axis=0)
            solved = episode_reward > 0
            assert np.all((np.abs(episode_reward) < 1e-6) | (np.abs(episode_reward - 10.) < 1e-6))
            np.testing.assert_array_equal(np.asarray(first_rollout.actions[0]), first_actions)
            np.testing.assert_array_equal(np.asarray(first_rollout.agent_outs['logits'][0]), np.zeros((batch, 4), np.float32))
            observation = np.asarray(first_rollout.observations['observation'][0])
            assert np.all(observation == observation[:1]), 'First states differ across action arms'
            # Evaluate the actual original meta-network interface, without
            # persisting its returned meta-state or performing optimization.
            outputs = []
            for begin in range(0, batch, 64):
                group = jax.tree.map(lambda x: x[:, begin:begin + 64], first_rollout)
                values = jax.device_get(probe(learner, group, jax.random.PRNGKey(8800 + state_index)))
                outputs.append({name: np.asarray(value)[0] for name, value in values.items()
                                if np.asarray(value).ndim >= 2 and np.asarray(value).shape[:2] == (28, 64)})
            fields = {name: np.concatenate([value[name] for value in outputs], axis=0)
                      for name in outputs[0]}
            for name, value in fields.items():
                if np.issubdtype(value.dtype, np.inexact):
                    assert np.isfinite(value).all(), name
            q = fields['q_raw']
            q_transformed = fields['q_transformed']
            pi = fields['pi']
            target_pi = fields['pi_hat']
            chosen_q = _gather_selected(q, first_actions)
            chosen_target_q = _gather_selected(fields['target_q_raw'], first_actions)
            chosen_pi = _gather_selected(pi, first_actions)
            chosen_target_pi = _gather_selected(target_pi, first_actions)
            lift = np.log(np.maximum(chosen_target_pi, 1e-30)) - np.log(np.maximum(chosen_pi, 1e-30))
            arm_results = []
            q_means = []
            mc_means = []
            for action in range(4):
                arm = first_actions == action
                mc_mean, mc_se = _mean_se(mc[arm])
                q_mean = float(chosen_q[arm].mean())
                q_means.append(q_mean)
                mc_means.append(mc_mean)
                arm_results.append(dict(
                    action=action, action_name=ACTION_NAMES[action], episodes=int(arm.sum()),
                    solved=int(solved[arm].sum()), solve_rate=float(solved[arm].mean()),
                    mean_discounted_mc=mc_mean, mc_standard_error=mc_se,
                    predicted_q=q_mean, transformed_bin_expectation=float(q_transformed[arm, action].mean()),
                    target_network_q=float(chosen_target_q[arm].mean()),
                    q_minus_mc=q_mean - mc_mean,
                    current_action_probability=float(chosen_pi[arm].mean()),
                    target_chosen_action_probability=float(chosen_target_pi[arm].mean()),
                    mean_target_logp_lift=float(lift[arm].mean()),
                    target_chosen_probability_gain_fraction=float((chosen_target_pi[arm] > chosen_pi[arm]).mean()),
                    mean_advantage=float(fields['adv'][arm].mean()),
                    mean_normalized_advantage=float(fields['normalized_adv'][arm].mean()),
                    negative_advantage_fraction=float((fields['adv'][arm] < 0).mean()),
                    mean_retrace_target=float(fields['q_target'][arm].mean()),
                    mean_target_probability_of_right=float(target_pi[arm, 1].mean()),
                    mean_qv_advantage_taken=float(_gather_selected(fields['qv_adv'], first_actions)[arm].mean()),
                ))
            if state_name == 'ready_to_solve':
                winning = first_actions == 1
                np.testing.assert_allclose(mc[winning], 10., rtol=0, atol=1e-6)
                np.testing.assert_array_equal(ending[winning], np.zeros(repeats, dtype=int))
                np.testing.assert_allclose(fields['q_target'][winning], 10., atol=1e-3, rtol=1e-5)
            mc_best = int(np.argmax(mc_means))
            q_best = int(np.argmax(q_means))
            state_result = dict(
                state=state_name, physical_prefix=list(prefix), elapsed_physical_steps=len(prefix),
                remaining_time_limit=120 - len(prefix), repeats_per_action=repeats,
                q_by_action=q_means, mc_by_action=mc_means,
                q_argmax_action=q_best, mc_argmax_action=mc_best,
                q_argmax_matches_mc_argmax=(q_best == mc_best),
                q_rank_of_mc_best=int(1 + np.sum(np.asarray(q_means) > q_means[mc_best])),
                mean_absolute_action_value_error=float(np.abs(np.asarray(q_means) - mc_means).mean()),
                q_margin_right_over_others=float(q_means[1] - np.mean([q_means[a] for a in [0, 2, 3]])),
                mc_margin_right_over_others=float(mc_means[1] - np.mean([mc_means[a] for a in [0, 2, 3]])),
                action_arms=arm_results,
                first_action_behavior='Uniform stratified assignment; behavior logits zero at t0, native frozen policy afterward',
                meta_state='Checkpoint lifetime/EMA/target-parameter state held fixed for every original28x64 call; returned meta-state discarded',
            )
            state_summaries.append(state_result)
            np.savez_compressed(directory / f'{state_name}.npz',
                first_actions=first_actions, mc=mc, episode_solved=solved, first_terminal_index=ending,
                initial_observation=observation[0], q_raw=q, q_transformed=q_transformed,
                target_q_raw=fields['target_q_raw'], pi=pi, pi_hat=target_pi,
                adv=fields['adv'], normalized_adv=fields['normalized_adv'],
                qv_adv=fields['qv_adv'], normalized_qv_adv=fields['normalized_qv_adv'],
                q_target=fields['q_target'], q_td=fields['q_td'],
                v_pi=fields['v_pi'], target_v_pi=fields['target_v_pi'],
            )
            print('BRANCH', case['name'], state_name, 'Q', q_means, 'MC', mc_means,
                  'right_target', arm_results[1]['target_chosen_action_probability'], flush=True)
        result = dict(case=case, provenance=provenance, repeats_per_action=repeats,
                      action_names=list(ACTION_NAMES), states=state_summaries,
                      discounted_return_gamma=DISCOUNT, frozen_weights_sha256=frozen_weight_hash,
                      no_training_or_persisted_meta_updates=True,
                      interpretation='Same-state action-conditioned Monte Carlo estimates remove realized-success selection as a value-calibration confound. Continuations are stochastic samples, except ready_to_solve/right whose true future return is exactly10.')
        assert weight_sha256() == frozen_weight_hash
        save(directory / 'summary.json', result)
        all_summaries.append(result)
        save(output / 'summary.progress.json', all_summaries)
    save(output / 'summary.json', all_summaries)
    print('BRANCH_PROBES_COMPLETE', len(all_summaries), 'checkpoint cases', flush=True)
    return all_summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/q_audit')
    parser.add_argument('--repeats', type=int, default=128)
    parser.add_argument('--checkpoint-root', default='/workspace/disco-replay-staleness/results/replay_staleness')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    run(args.out, args.repeats, args.checkpoint_root, args.cases, args.seeds)
