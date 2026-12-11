"""Measure the paired effect of the advantage EMA on saved successful actions."""
import json
from pathlib import Path
import pickle

import jax
import numpy as np
from dm_env import specs
from disco_rl import agent as official
from disco_experiments.agents import load_disco103
from diagnostics.common import save
from diagnostics.q_trajectories import target_probe
from diagnostics.sokoban_credit_update import load_batch, find_batch
from diagnostics.sokoban_credit_trace import episode_states


def run():
    agent = official.Agent(single_observation_spec={'observation': specs.Array((10,10,16), np.float32)},
                           single_action_spec=specs.BoundedArray((), np.int32, 0, 3),
                           agent_settings=official.get_settings_disco(), batch_axis_name=None)
    probe = target_probe(agent, load_disco103())
    initial_ema = agent.update_rule._adv_ema.init_state()
    reports = []
    for seed in range(3):
        source = Path('results/recovery/sokoban_native50k_source') / f'fixed_two__fresh0__seed{seed}'
        with (source / 'policy.pkl').open('rb') as handle:
            learner = jax.device_put(pickle.load(handle))
        folder = Path('results/q_audit') / f'fixed_original50k__seed{seed}'
        batch = load_batch(folder / 'sample_batch.npz')
        with np.load(folder / 'trajectories.npz') as archive:
            data = {k: archive[k] for k in ('actions','rewards','pi_logits','pi_hat','first_episode_valid','first_episode_success')}
        t, b = find_batch(batch, data)
        key, _, _ = jax.random.split(jax.random.PRNGKey(740000 + seed), 3)
        for _ in range(t // 28 + 1):
            key, _ = jax.random.split(key)
        rng = jax.random.fold_in(key, b)
        native = jax.device_get(probe(learner, batch, rng))
        fresh = learner.replace(meta_state={**learner.meta_state, 'adv_ema_state': initial_ema})
        modified = jax.device_get(probe(fresh, batch, rng))
        archive_error = float(np.max(np.abs(native['pi_hat'] - data['pi_hat'][t:t+28,b:b+64])))
        np.testing.assert_allclose(native['pi_logits'], data['pi_logits'][t:t+28,b:b+64], atol=1e-4, rtol=2e-5)
        for field in ('adv','q_target','pi','q_td','normalized_q_td'):
            np.testing.assert_array_equal(native[field], modified[field])
        episodes = []
        for stream in range(b, b+64):
            n = int(data['first_episode_valid'][:,stream].sum())
            if not data['first_episode_success'][stream] or not t <= n-1 < t+28:
                continue
            actions = data['actions'][:n,stream]
            _, _, kept, solved = episode_states(actions)
            assert solved
            row = {'stream':stream}
            for label, result in [('saved',native),('fresh',modified)]:
                times = kept[kept >= t]
                idx = (times-t, stream-b, actions[times])
                lift = np.log(result['pi_hat'][idx]) - np.log(result['pi'][idx])
                assert np.isfinite(lift).all()
                row[label] = {'setup_mean':float(lift[:-1].mean()), 'final':float(lift[-1])}
            episodes.append(row)
        reports.append({'seed':seed,'episodes':episodes,'archived_target_max_abs_error':archive_error,'normalized_adv_max_change':float(np.max(np.abs(native['normalized_adv']-modified['normalized_adv']))),'pi_hat_max_change':float(np.max(np.abs(native['pi_hat']-modified['pi_hat'])))})
        print(json.dumps(reports[-1]), flush=True)
    save(Path('results/sokoban_research/advantage_probe.json'), reports)


if __name__ == '__main__':
    run()
