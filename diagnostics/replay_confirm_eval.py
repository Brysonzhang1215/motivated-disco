"""Independent sampled evaluation of frozen replay-ablation policies.

This module performs no learning or checkpoint mutation. It reuses the primary
Sokoban evaluator and validation boards, with a separate bank of 16 evaluation
keys shared by every policy in a task/seed comparison. Each key evaluates 128
episodes, for 2,048 episodes per policy. For randomized Sokoban, this is sixteen
sampled episodes on each of the same 128 development-validation layouts; it is
not a new level split or a change to the extension-selection criterion.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, save
from diagnostics.env import DiagnosticEnv, boards_for

FRESH_COUNTS = (0, 2, 8)
SEEDS = (0, 1, 2)
REPEATS = 16
EPISODES_PER_REPEAT = 128
NOTE = (
    'Independent frozen-policy sampled evaluation only; no training, optimizer '
    'step or extension-criterion change. Evaluation keys are separate from '
    'training and primary 128-episode evaluation. The validation layouts are '
    'the same as the primary experiment.'
)


def _policy_paths(root, task, seed, include_extended=False):
    paths = [
        ('primary', fresh, root / f'{task}__fresh{fresh}__seed{seed}')
        for fresh in FRESH_COUNTS
    ]
    if task == 'fixed_two':
        paths.extend(
            ('original_cadence', fresh,
             root / 'original_cadence' / f'{task}__fresh{fresh}__seed{seed}')
            for fresh in (0, 2)
        )
    if include_extended and task == 'fixed_two':
        paths.extend(('extended', fresh, root / 'extended' / f'{task}__fresh{fresh}__seed{seed}') for fresh in (0, 8))
    return paths


def _load_frozen_params(directory, task, fresh, seed):
    result_path = directory / 'result.json'
    policy_path = directory / 'policy.pkl'
    result = json.loads(result_path.read_text())
    config = result['config']
    assert result['completed'], f'Incomplete policy: {directory}'
    assert config['task'] == task and int(config['seed']) == seed
    assert int(config['fresh_trajectories']) == fresh
    assert float(config['learning_rate']) == .0003
    assert config.get('reward', 'sparse') == 'sparse'
    assert config.get('reset', 'explicit') == 'explicit'
    with policy_path.open('rb') as handle:
        learner = pickle.load(handle)  # Trusted checkpoints made by this project.
    params = learner.params
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)), policy_path
    return jax.device_put(params), config


def run(root='results/replay_staleness', include_extended=False):
    root = Path(root)
    # Fail before doing expensive evaluation if an expected completed policy is
    # absent. No missing condition is silently skipped or assigned zero success.
    for task in ('fixed_two', 'randomized_two'):
        for seed in SEEDS:
            for _, _, directory in _policy_paths(root, task, seed, include_extended):
                assert (directory / 'result.json').is_file(), directory
                assert (directory / 'policy.pkl').is_file(), directory

    records = []
    for task in ('fixed_two', 'randomized_two'):
        train, validation, num_boxes = boards_for(task)
        env = DiagnosticEnv(train, 2, num_boxes=num_boxes,
                            reward_mode='sparse', reset_mode='explicit')
        agent = build_agent(env, {'learning_rate': .0003})
        assert agent.settings.to_dict() == official.get_settings_disco().to_dict()

        def policy(params, observation):
            batch_size = observation['observation'].shape[0]
            outputs, _ = agent._network.one_step(
                params, {}, observation, jnp.zeros(batch_size, bool))
            return outputs['logits']

        evaluate = evaluator(validation, num_boxes, policy,
                             reward_mode='sparse', reset_mode='explicit',
                             repeats=128 if task == 'fixed_two' else 1)
        # Vectorization preserves each independent repeat's PRNG key while
        # sharing parameters and doing no learning. Only scalar summaries return.
        evaluate_repeats = jax.jit(jax.vmap(evaluate, in_axes=(None, 0)))
        initialize = jax.jit(agent.initial_learner_state)
        board_hash = hashlib.sha256(
            np.asarray(validation[0]).tobytes() + np.asarray(validation[1]).tobytes()
        ).hexdigest()

        for seed in SEEDS:
            keys = jnp.stack([
                jax.random.fold_in(jax.random.PRNGKey(610000 + seed), index)
                for index in range(REPEATS)
            ])
            # Match the parent training harness's key split exactly.
            _, learner_key, _, _ = jax.random.split(jax.random.PRNGKey(seed), 4)
            initial = initialize(learner_key)
            candidates = [('untrained', None, initial.params, None, None)]
            for scope, fresh, directory in _policy_paths(root, task, seed, include_extended):
                params, config = _load_frozen_params(directory, task, fresh, seed)
                candidates.append((scope, fresh, params, directory, config))

            for scope, fresh, params, directory, config in candidates:
                values = jax.device_get(evaluate_repeats(params, keys))
                assert all(np.isfinite(np.asarray(x)).all() for x in values.values())
                counts = np.rint(np.asarray(values['success_rate']) * EPISODES_PER_REPEAT).astype(np.int64)
                assert counts.shape == (REPEATS,)
                assert np.all((counts >= 0) & (counts <= EPISODES_PER_REPEAT))
                np.testing.assert_allclose(values['episodes'], EPISODES_PER_REPEAT)
                episodes = REPEATS * EPISODES_PER_REPEAT
                solved = int(counts.sum())
                record = dict(
                    scope=scope, task=task, fresh=fresh, seed=seed,
                    episodes=episodes, solved=solved, success_rate=solved / episodes,
                    entropy=float(np.mean(values['entropy'])),
                    external_return=float(np.mean(values['external_return'])),
                    deadlock_rate=float(np.mean(values['deadlock_rate'])),
                    mean_max_boxes=float(np.mean(values['boxes'])),
                    mean_final_boxes=float(np.mean(values['final_boxes'])),
                    blocked_fraction=float(np.mean(values['blocked_fraction'])),
                    solved_by_repeat=counts.tolist(),
                    repeats=REPEATS, episodes_per_repeat=EPISODES_PER_REPEAT,
                    evaluation_key_base=610000 + seed,
                    evaluation_key_indices=list(range(REPEATS)),
                    validation_board_sha256=board_hash,
                    unique_validation_layouts=len(validation[0]),
                    source_policy=str(directory / 'policy.pkl') if directory else None,
                    collections_per_update=config.get('collections_per_update') if config else None,
                    entropy_aggregation='Mean of 16 repeat-group active-step entropy means',
                    note=NOTE,
                )
                records.append(record)
                # Persist measured progress after each policy, without exposing
                # a partially completed file as the final confirmation artifact.
                save(root / ('confirmatory_evaluation_with_extensions.progress.json' if include_extended else 'confirmatory_evaluation.progress.json'), records)
                print('CONFIRM', scope, task, f'fresh={fresh}', f'seed={seed}',
                      f'solved={solved}/{episodes}', f'success={solved / episodes:.6f}',
                      flush=True)

    assert len(records) == (36 if include_extended else 30)
    assert all(record['episodes'] == 2048 for record in records)
    save(root / ('confirmatory_evaluation_with_extensions.json' if include_extended else 'confirmatory_evaluation.json'), records)
    print('CONFIRMATORY_EVALUATION_COMPLETE', len(records), 'frozen policies', flush=True)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='results/replay_staleness')
    parser.add_argument('--include-extended',action='store_true')
    args=parser.parse_args();run(args.root,args.include_extended)
