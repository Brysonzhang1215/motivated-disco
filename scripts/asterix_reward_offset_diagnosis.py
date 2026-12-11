"""Measure common reward drift on disposable copies of Asterix checkpoints on Runpod."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from disco_experiments.asterix_intrinsic import IntrinsicEngine, LifetimeRunner, history_network, tree_digest
from disco_experiments.asterix_train import build
from disco_experiments.doorkey_train import digest, save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.intrinsic import masked_mean


def scalar(x):
    return float(np.asarray(x).item())


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    assert a.size and np.isfinite(a).all()
    return dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                positive=int((a > 0).sum()), negative=int((a < 0).sum()), count=int(a.size))


@jax.jit
def dot_gradients(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def examine(path, config, engine, raw_net, raw_mean, forks, *, exact_cap):
    before = digest(path)
    with path.open('rb') as stream:
        snapshot = pickle.load(stream)
    models = jax.device_put(snapshot['models'])
    verify_frozen_rule(models, engine.eta)
    life = snapshot['life']
    actions = life['env'].steps
    params = models.reward.params
    if exact_cap:
        life = life | dict(previous=None, previous_memory=life['state'].reward_memory)
    template = pickle.dumps(life, protocol=pickle.HIGHEST_PROTOCOL)
    original_penalty, original_add = engine.mean_penalty, engine.add_gradients
    captured = {}

    def capture_penalty(weights, data, memory, active):
        value, grad = original_penalty(weights, data, memory, active)
        captured.update(penalty=grad, data=data, memory=memory, active=active)
        return value, grad

    def capture_add(left, right):
        if captured.get('penalty') is right:
            captured['game'] = left
        return original_add(left, right)

    rows = []
    engine.mean_penalty, engine.add_gradients = capture_penalty, capture_add
    try:
        for fork in range(forks):
            branch = pickle.loads(template)
            branch['replay'].rng = np.random.default_rng(491_000 + fork)
            branch['state'] = branch['state']._replace(key=jax.random.fold_in(branch['state'].key, 491_000 + fork))
            runner = LifetimeRunner(engine, models, branch)
            captured.clear()
            log = runner.window(config['lifetime_bootstrap_horizon'])
            game, penalty = captured['game'], captured['penalty']
            data, memory, valid = (captured[k] for k in ('data', 'memory', 'active'))
            game_bias = scalar(game['intrinsic_reward']['b'])
            penalty_bias = scalar(penalty['intrinsic_reward']['b'])
            mean = log['mean_raw_score']
            np.testing.assert_allclose(penalty_bias, 2 * config['mean_raw_penalty'] * mean, atol=2e-10, rtol=1e-5)
            assert abs(penalty_bias) > 1e-10
            # The regularizer's gradient equals 2*lambda*mean(z) times the
            # gradient of mean(z). This measures the common shift through ALL weights.
            task_mean_direction = -scalar(dot_gradients(game, penalty)) / penalty_bias
            task_only, _ = engine.finish_reward(models.reward, game)
            with_reg = scalar(raw_mean(runner.models.reward.params, data, memory, valid))
            without_reg = scalar(raw_mean(task_only.params, data, memory, valid))
            init = scalar(raw_mean(params, data, memory, valid))
            np.testing.assert_allclose(init, mean, rtol=0, atol=1e-6)
            rows.append(dict(fork=fork, diagnostic_actions=int(runner.env.steps - actions),
                             game_descent_on_uniform_raw_bias=-game_bias,
                             penalty_descent_on_uniform_raw_bias=-penalty_bias,
                             game_descent_effect_on_mean_raw_score=task_mean_direction,
                             adam_game_only_mean_change=without_reg - init,
                             adam_game_and_penalty_mean_change=with_reg - init,
                             marginal_effect_of_this_penalty_step=with_reg - without_reg))
    finally:
        engine.mean_penalty, engine.add_gradients = original_penalty, original_add
    assert digest(path) == before
    replay = life['replay']
    burn = config['replay_burn_in']
    chunks = []
    for i in range(0, replay.size, 16):
        batch, memory = replay.sample_indices(np.arange(i, min(i + 16, replay.size)))
        active = batch.discounts[:-1] > 0
        raw, _ = raw_net(params, batch, memory, active)
        chunks.append(np.asarray(raw[burn:])[active[burn:]].astype(np.float64))
    raw = np.concatenate(chunks)
    calibrated = calibration_check(raw)
    return dict(actions=actions, checkpoint_sha256=before, reward_digest=tree_digest(params),
                head_bias=scalar(params['intrinsic_reward']['b']), raw_score_mean=float(raw.mean()),
                rows=rows, gradients={k:describe([row[k] for row in rows]) for k in rows[0]
                                      if k not in ('fork', 'diagnostic_actions')},
                replay_calibration=calibrated, physical_actions_on_copies=sum(row['diagnostic_actions'] for row in rows))


def calibration_check(raw):
    reward = np.tanh(raw)
    baseline = float(reward.mean())
    # Determine the calibration from the shifted raw values and fixed reference
    # mean alone, without supplying the known shift to the root finder.
    shifted = raw + 6.7
    low, high = float(shifted.min() - 20), float(shifted.max() + 20)
    for _ in range(60):
        center = (low + high) / 2
        if np.tanh(shifted - center).mean() > baseline:
            low = center
        else:
            high = center
    center = (low + high) / 2
    recovered = np.tanh(shifted - center)
    error = float(np.max(abs(recovered - reward)))
    assert error < 1e-10
    return dict(valid_moves=int(raw.size), reference_mean=baseline, reference_std=float(reward.std()),
                added_uniform_raw_shift=6.7, ordinary_shifted_mean=float(np.tanh(shifted).mean()),
                calibrated_shift=center, max_abs_reward_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--forks', type=int, default=16)
    args = parser.parse_args()
    assert args.forks >= 2 and len(jax.devices('gpu')) == 1 and '4090' in jax.devices()[0].device_kind
    parent = args.work / 'parent/discovery'
    pilot = args.work / 'pilot/discovery'
    config = json.loads((parent / 'config.json').read_text())
    assert config['discovery_steps'] == 20_000_000 and config['mean_raw_penalty'] == 1e-5
    with (parent / 'lifetime_0.pkl').open('rb') as stream:
        engine = IntrinsicEngine(build(pickle.load(stream)['life']['env'], config), config)
    raw_net = jax.jit(history_network(config['hidden_size'], 6, raw_scores=True).apply)

    @jax.jit
    def raw_mean(params, data, memory, active):
        raw, _ = raw_net(params, data, memory, active)
        return masked_mean(raw, active)

    paths = [(pilot / 'first_evaluation.pkl', False), (pilot / 'lifetime_0.pkl', True),
             (parent / 'lifetime_0.pkl', True)]
    input_hashes = {path.as_posix():digest(path) for path, _ in paths}
    result = dict(passed=False, device=jax.devices()[0].device_kind, forks_per_checkpoint=args.forks,
                  production_discovery_steps_added=0, production_training_steps_added=0,
                  method='Independent policy and replay draws from the same saved environment and optimizer '
                         'at each checkpoint. Each disposable branch computes one local ten-update meta-window. '
                         'Game-only and combined candidate Adam steps use identical historical moments. '
                         'Common-shift calibration is an offline replay test, not a performance test.',
                  checkpoints=[])
    for path, capped in paths:
        record = examine(path, config, engine, raw_net, raw_mean, args.forks, exact_cap=capped)
        result['checkpoints'].append(record)
        save_json(args.output.with_name('partial.json'), result)
        print('CHECKED', record['actions'], json.dumps(record['gradients']), flush=True)
    assert all(digest(Path(path)) == expected for path, expected in input_hashes.items())
    result.update(passed=True, input_files_verified=True, source_sha256=digest(Path(__file__)))
    save_json(args.output, result)


if __name__ == '__main__':
    main()
