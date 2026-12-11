"""Check the raw-score loss and its path into the actual Asterix outer update."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from disco_experiments.asterix_env import AsterixBatch
from disco_experiments.asterix_intrinsic import (
    IntrinsicEngine, LifetimeRunner, dummy_rollout, history_network, start_lifetime, tree_digest,
)
from disco_experiments.asterix_train import build
from disco_experiments.doorkey_train import save_json
from disco_experiments.frozen_intrinsic import verify_frozen_rule
from disco_experiments.intrinsic import zero_memory


def check(config, output):
    device = jax.devices()[0]
    assert device.platform == 'gpu' and '4090' in device.device_kind
    coefficient = config['mean_raw_penalty']
    agent = build(AsterixBatch([86000, 86001]), config)
    engine = IntrinsicEngine(agent, config)
    example = dummy_rollout(config)
    models = engine.initialize(jax.random.PRNGKey(config['meta_seed']), example)
    params = models.reward.params
    verify_frozen_rule(models, engine.eta)
    memory = zero_memory(config['actor_streams'], config['hidden_size'])
    valid = (example.discounts[:-1] > 0).at[::3, 1].set(False)
    raw_head = history_network(config['hidden_size'], 6, raw_scores=True)
    raw, _ = raw_head.apply(params, example, memory, valid)
    reward, _ = engine.reward.apply(params, example, memory, valid)
    np.testing.assert_allclose(reward, jnp.tanh(raw), atol=2e-7, rtol=0)
    measured = []
    for shift in (-16., 0., 16.):
        head = params['intrinsic_reward']
        shifted = {**params, 'intrinsic_reward': {**head, 'b': head['b'] + shift}}
        (loss, stats), grad = engine.mean_penalty(shifted, example, memory, valid)
        mean = float(np.asarray(raw)[np.asarray(valid)].mean()) + shift
        bias_gradient = float(np.asarray(grad['intrinsic_reward']['b']).item())
        np.testing.assert_allclose(stats['mean_raw_score'], mean, atol=5e-6, rtol=2e-6)
        np.testing.assert_allclose(loss, coefficient * mean**2, rtol=1e-5, atol=1e-11)
        np.testing.assert_allclose(bias_gradient, 2 * coefficient * mean, atol=1e-10, rtol=1e-5)
        if shift:
            saturated, _ = engine.reward.apply(shifted, example, memory, valid)
            assert np.all(np.abs(np.asarray(saturated)[np.asarray(valid)]) > .999999)
            assert np.sign(bias_gradient) == np.sign(shift)
        measured.append(dict(raw_mean=mean, loss=float(loss), bias_gradient=bias_gradient))
    (loss, _), grad = engine.mean_penalty(params, example, memory, jnp.zeros_like(valid))
    assert float(loss) == float(optax.global_norm(grad)) == 0.

    # Both agents see identical trajectories until the first outer update.
    # A changed reward optimizer step is the only allowed difference there.
    same_seed = config['meta_seed']
    runners, logs = [], []
    for config_variant in (config | {'mean_raw_penalty': 0.}, config):
        e = IntrinsicEngine(agent, config_variant)
        initial = e.initialize(jax.random.PRNGKey(same_seed), example)
        assert tree_digest(initial) == tree_digest(models)
        runner = LifetimeRunner(e, initial, start_lifetime(config_variant, 100, e))
        runner.warmup()
        logs.append(runner.window(config['lifetime_steps']))
        verify_frozen_rule(runner.models, e.eta)
        runners.append(runner)
    original, treatment = runners
    assert original.env.steps == treatment.env.steps
    assert tree_digest(original.state.learner) == tree_digest(treatment.state.learner)
    assert tree_digest(original.models.lifetime) == tree_digest(treatment.models.lifetime)
    assert tree_digest(original.models.reward.params) != tree_digest(treatment.models.reward.params)
    np.testing.assert_allclose(logs[1]['task_grad_norm'], logs[0]['reward_grad'], rtol=1e-5)
    assert logs[1]['penalty_grad_norm'] > 0
    save_json(output, dict(passed=True, device=device.device_kind, coefficient=coefficient,
                          masked_analytic_gradients=measured, empty_batch_zero=True,
                          same_initial_models=True, same_first_window_learner_and_value=True,
                          release_rule_frozen=True, changed_reward_update=True,
                          first_window=logs[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(json.loads(args.config.read_text()), args.output)
