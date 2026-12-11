"""Runpod numerical checks and comparison for the intrinsic-only Asterix run."""
import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from disco_experiments.asterix_env import AsterixBatch
from disco_experiments.asterix_train import actor_fn, build, compact_score, evaluate, native_metadata
from disco_experiments.asterix_verify import equal_trees, preflight as native_preflight
from disco_experiments.asterix_intrinsic import (
    IntrinsicEngine, LifetimeRunner, dummy_rollout, source_hashes, start_lifetime, tree_digest,
)
from disco_experiments.doorkey_train import digest, save_json
from disco_experiments.frozen_intrinsic import FrozenRule, verify_frozen_rule
from disco_experiments.intrinsic import Trainable, history_network as legacy_history, learning_rollout, zero_memory


def close_trees(a, b, *, atol=2e-6, rtol=2e-5):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    maximum = 0.
    for x, y in zip(jax.tree.leaves(jax.device_get(a)), jax.tree.leaves(jax.device_get(b)), strict=True):
        np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)
        if np.asarray(x).size: maximum = max(maximum, float(np.max(np.abs(np.asarray(x)-np.asarray(y)))))
    return maximum


def preflight(config, output, baseline):
    assert jax.devices()[0].platform == 'gpu'
    output.mkdir(parents=True, exist_ok=True)
    native_preflight(config, output)
    env = AsterixBatch(range(86000, 86000 + config['actor_streams']))
    agent = build(env, config)
    engine = IntrinsicEngine(agent, config)
    example = dummy_rollout(config)
    models = engine.initialize(jax.random.PRNGKey(config['meta_seed']), example)
    verify_frozen_rule(models, engine.eta)
    assert isinstance(models.rule, FrozenRule)
    assert [n for n in models._fields if isinstance(getattr(models, n), Trainable)] == ['reward', 'lifetime']
    memory = zero_memory(config['actor_streams'], config['hidden_size'])
    # Adding an explicit active mask preserves the existing network architecture.
    for lifetime, network in [(False, engine.reward), (True, engine.lifetime)]:
        old = legacy_history(config['hidden_size'], 6, lifetime_value=lifetime)
        key = jax.random.PRNGKey(86100 + int(lifetime))
        params = old.init(key, example, memory)
        equal_trees(params, network.init(key, example, memory, example.discounts[:-1] > 0))
        close_trees(old.apply(params, example, memory), network.apply(params, example, memory, example.discounts[:-1] > 0))
    runner = LifetimeRunner(engine, models, start_lifetime(config, 100, engine), audit=True)
    runner.warmup()
    # Stored context reconstructs the current chunk's online reward with fixed weights.
    before_memory = runner.state.reward_memory
    raw, active, labelled = runner.collect_chunk()
    replay = runner.saved['replay']
    index = (replay.cursor - config['actor_streams']) % replay.capacity
    stored, stored_memory = replay.sample_indices((index + np.arange(config['actor_streams'])) % replay.capacity)
    regenerated, _ = engine.reward.apply(models.reward.params, stored, stored_memory, stored.discounts[:-1] > 0)
    replay_error = close_trees(regenerated[config['replay_burn_in']:], labelled.rewards[1:])
    rng = copy.deepcopy(replay.rng)
    # Read a complete sample and verify serialization, including memory and RNG.
    restored = pickle.loads(pickle.dumps(replay))
    equal_trees(replay.sample_context(64), restored.sample_context(64))
    replay.rng = rng
    _, recomputed_memory = engine.label(models.reward.params, raw, before_memory, active)
    equal_trees(runner.state.reward_memory, recomputed_memory)
    ignored = jnp.zeros_like(active)
    zeroed, unchanged = engine.label(models.reward.params, raw, before_memory, ignored)
    equal_trees(unchanged, before_memory)
    assert np.all(np.asarray(zeroed.rewards) == 0)
    # The lifetime value at t cannot see the action's future external reward.
    values, _ = engine.value_forward(models.lifetime.params, raw, memory, active)
    changed = raw.replace(rewards=raw.rewards.at[1].add(100.))
    changed_values, _ = engine.value_forward(models.lifetime.params, changed, memory, active)
    equal_trees(values[0], changed_values[0])
    close_trees(runner.state.reward_memory, recomputed_memory)

    logs = runner.window(1000000)
    assert runner.last_query_policy_digest == tree_digest(runner.state.learner.params)
    assert logs['reward_grad'] > 0 and logs['lifetime_grad'] > 0 and logs['global_update_norm'] > 0
    verify_frozen_rule(runner.models, engine.eta)
    for name in ('reward', 'lifetime'):
        assert tree_digest(getattr(runner.models, name).params) != tree_digest(getattr(models, name).params)
    initial, batches, memories, keys = runner.last_window
    first = jax.tree.map(lambda x: x[0], batches)
    first_memory = jax.tree.map(lambda x: x[0], memories)
    rewards, _ = engine.reward.apply(models.reward.params, first, first_memory, first.discounts[:-1] > 0)
    batch = learning_rollout(jax.tree.map(lambda x: x[config['replay_burn_in']:], first), rewards[config['replay_burn_in']:])
    @jax.jit
    def compare_update_modes(learner, fixed_batch, key):
        ordinary = agent.learner_step(key, fixed_batch, learner, fixed_batch.first_state(time_axis=0),
                                      engine.eta, is_meta_training=False)[0]
        differentiable = agent.learner_step(key, fixed_batch, learner, fixed_batch.first_state(time_axis=0),
                                            engine.eta, is_meta_training=True)[0]
        return ordinary, differentiable
    ordinary, differentiable = compare_update_modes(initial, batch, keys[0])
    primal_error = close_trees(ordinary, differentiable)
    # A detached reward intentionally removes the entire reward-parameter gradient.
    _, pullback = jax.vjp(lambda phi: engine.adapt(jax.lax.stop_gradient(phi), initial, batches, memories, keys)[0], models.reward.params)
    zeros, = pullback(jax.tree.map(jnp.ones_like, ordinary.params))
    assert float(optax.global_norm(zeros)) == 0.

    # Resume one full collect/replay/10-update/meta-update window exactly.
    snapshot = pickle.dumps(runner.snapshot())
    saved_models = jax.device_get(runner.models)
    states = []
    for _ in range(2):
        restored_runner = LifetimeRunner(engine, jax.device_put(saved_models), pickle.loads(snapshot), audit=True)
        restored_runner.window(1000000)
        states.append((restored_runner.snapshot(), jax.device_get(restored_runner.models)))
    equal_trees(states[0][0]['state'], states[1][0]['state'])
    equal_trees(states[0][1], states[1][1])
    assert pickle.dumps(states[0][0]['env']) == pickle.dumps(states[1][0]['env'])
    assert pickle.dumps(states[0][0]['replay']) == pickle.dumps(states[1][0]['replay'])

    # Profile steady-state windows after compilation; none become discovery data.
    physical_before = restored_runner.env.steps
    started = time.monotonic()
    for _ in range(12): restored_runner.window(1000000)
    seconds = time.monotonic() - started
    actions = restored_runner.env.steps - physical_before
    # End on an exact arbitrary count, folding the partial tail into the outer query.
    target = restored_runner.env.steps + 821
    restored_runner.window(target)
    assert restored_runner.env.steps == target
    verify_frozen_rule(restored_runner.models, engine.eta)
    # Exercise the actual phase drivers and the discovery-to-fresh-agent boundary.
    from disco_experiments.asterix_intrinsic_discover import discover
    from disco_experiments.asterix_intrinsic_train import train
    smoke = config | dict(discovery_steps=10000, lifetimes=2, lifetime_steps=5000,
                          training_steps=2000, evaluation_every=1000, checkpoint_every=1000,
                          discovery_evaluation_every=5000, development_episodes=4,
                          final_episodes=8, checkpoint_selection='preflight_only')
    smoke_discovery, smoke_train = output / 'smoke_discovery', output / 'smoke_training'
    discover(smoke, smoke_discovery, None)
    verify_discovery(smoke, smoke_discovery)
    train(smoke, smoke_train, None, smoke_discovery, baseline)
    smoke_result = json.loads((smoke_train / 'result.json').read_text())
    assert smoke_result['completed'] and smoke_result['physical_steps'] == 2000
    with (smoke_train / 'checkpoint.pkl').open('rb') as f: frozen_checkpoint = pickle.load(f)
    with (smoke_discovery / 'discovery.pkl').open('rb') as f: frozen_models = pickle.load(f)['models']
    frozen_engine = IntrinsicEngine(build(frozen_checkpoint['env'], smoke), smoke)
    continuation = []
    for _ in range(2):
        clone = pickle.loads(pickle.dumps(frozen_checkpoint))
        learner, actor, key, reward_memory = jax.device_put(clone['state'])
        from disco_experiments.asterix_intrinsic import State
        state = State(learner, actor, key, reward_memory, zero_memory(smoke['actor_streams'], smoke['hidden_size']))
        resumed = LifetimeRunner(frozen_engine, jax.device_put(frozen_models), dict(env=clone['env'], state=state, collections=0))
        raw, active, labelled = resumed.collect_chunk(remember=False)
        continuation.append(jax.device_get((raw, labelled, resumed.state)))
    equal_trees(*continuation)
    proof = dict(passed=True, config=config, device=jax.devices()[0].device_kind,
        only_reward_and_lifetime_trainable=True, frozen_rule_verified=True,
        network_architecture_matches_existing_intrinsic=True,
        native_environment_verified=True, terminal_and_reset_masks_verified=True,
        value_is_causal=True, replay_and_memory_serialization_exact=True,
        replay_online_reward_max_error=replay_error,
        replay_meta_gradient_nonzero=logs['reward_grad'], lifetime_gradient_nonzero=logs['lifetime_grad'],
        detached_reward_gradient_zero=True, meta_gradient_uses_actual_collected_policy=True,
        ordinary_and_differentiable_update_max_error=primal_error,
        next_full_meta_window_after_resume_exact=True, final_partial_query_exact_budget=True,
        phase_drivers_and_fresh_agent_transfer_verified=True, frozen_reward_resume_exact=True,
        profiled_windows=12, profiled_actions=actions, profiled_seconds=seconds,
        discovery_actions_per_second=actions / seconds,
        estimated_discovery_hours=config['discovery_steps'] / (actions / seconds) / 3600,
        preflight_actions_excluded_from_training=True,
        tested_discovery_actions=runner.env.steps + sum(s[0]['env'].steps - pickle.loads(snapshot)['env'].steps for s in states) +
                                 (restored_runner.env.steps - states[1][0]['env'].steps),
        source_hashes=source_hashes())
    save_json(output / 'intrinsic_preflight.json', proof)
    print('INTRINSIC_PREFLIGHT_VERIFIED', json.dumps(proof), flush=True)


def verify_discovery(config, discovery):
    result = json.loads((discovery / 'result.json').read_text())
    meta = json.loads((discovery / 'manifest.json').read_text())
    assert result['completed'] and result['physical_steps'] == config['discovery_steps']
    assert result['lifetimes'] == config['lifetimes']
    assert meta['source_hashes'] == source_hashes() and meta['native'] == native_metadata()
    assert digest(discovery / 'discovery.pkl') == result['discovery_sha256']
    with (discovery / 'discovery.pkl').open('rb') as f: saved = pickle.load(f)
    agent = build(AsterixBatch([86000, 86001]), config)
    engine = IntrinsicEngine(agent, config)
    verify_frozen_rule(saved['models'], engine.eta)
    assert tree_digest(saved['models'].reward.params) == result['reward_digest']
    assert tree_digest(saved['models'].lifetime.params) == result['lifetime_digest']
    initial_digests = []
    for life in result['completed_lifetimes']:
        assert life['physical_steps'] == config['lifetime_steps']
        assert life['warmup_steps'] + life['support_steps'] + life['query_steps'] == life['physical_steps']
        assert life['agent_updates'] == life['meta_updates'] * config['inner_steps']
        assert life['collections'] == life['warmup_collections'] + life['agent_updates'] + life['deferred_query_updates']
        initial_digests.append(life['initial_agent_digest'])
        assert life['initial_agent_digest'] != life['final_agent_digest']
    assert len(set(initial_digests)) == config['lifetimes']
    assert result['rule_outer_updates'] == 0
    proof = dict(passed=True, physical_steps=result['physical_steps'], lifetimes=result['lifetimes'],
        distinct_fresh_initial_agents=True, rule_parameters_bitwise_frozen=True,
        only_reward_and_lifetime_trainable=True, budget_accounting_exact=True,
        discovery_sha256=result['discovery_sha256'], reward_digest=result['reward_digest'])
    save_json(discovery / 'verification.json', proof)
    print('DISCOVERY_VERIFIED', json.dumps(proof), flush=True)


def verify_final(config, output, discovery, baseline):
    verify_discovery(config, discovery)
    result = json.loads((output / 'result.json').read_text())
    meta = json.loads((output / 'manifest.json').read_text())
    reference = json.loads((baseline / 'result.json').read_text())
    assert result['completed'] and result['physical_steps'] == config['training_steps']
    assert result['outer_updates'] == 0 and result['discovery_steps'] == config['discovery_steps']
    assert meta['source_hashes'] == source_hashes() and meta['native'] == native_metadata()
    assert json.loads((output / 'agent_settings.json').read_text()) == json.loads((baseline / 'agent_settings.json').read_text())
    for k, v in json.loads((baseline / 'config.json').read_text()).items(): assert config[k] == v, k
    for name in ('policy', 'checkpoint'): assert digest(output / (name + '.pkl')) == result[name + '_sha256']
    with (output / 'checkpoint.pkl').open('rb') as f: checkpoint = pickle.load(f)
    with (output / 'policy.pkl').open('rb') as f: params = pickle.load(f)
    with (discovery / 'discovery.pkl').open('rb') as f: models = pickle.load(f)['models']
    equal_trees(params, checkpoint['state'][0].params)
    assert checkpoint['env'].steps == config['training_steps']
    assert tree_digest(checkpoint['initial']) == result['fresh_initial_agent_digest']
    assert tree_digest(models.reward.params) == result['reward_digest'] == meta['reward_digest']
    agent = build(checkpoint['env'], config); act = actor_fn(agent)
    engine = IntrinsicEngine(agent, config)
    verify_frozen_rule(models, engine.eta)
    for mode in ('sampled', 'greedy', 'untrained', 'random'):
        policy = checkpoint['initial'] if mode in ('untrained', 'random') else params
        value = evaluate(policy, agent, act, config, config['final_seed_start'], config['final_episodes'],
                         'sampled' if mode == 'untrained' else mode)
        assert value == result['evaluation'][mode], mode
        print('REPRODUCED', mode, json.dumps(compact_score(value)), flush=True)
    native = evaluate(params, agent, act, config, config['final_seed_start'], config['evaluation_batch'], verify_native=True)
    assert native['returns'] == result['evaluation']['sampled']['returns'][:config['evaluation_batch']]
    assert native['lengths'] == result['evaluation']['sampled']['lengths'][:config['evaluation_batch']]
    assert digest(baseline / 'policy.pkl') == reference['policy_sha256']
    with (baseline / 'policy.pkl').open('rb') as f: original_policy = pickle.load(f)
    original = {mode: evaluate(original_policy, agent, act, config, config['final_seed_start'], config['final_episodes'], mode)
                for mode in ('sampled', 'greedy')}
    for mode in ('untrained', 'random'): assert result['evaluation'][mode] == reference['evaluation'][mode]
    comparison = dict(seed=config['seed'], training_steps_per_agent=config['training_steps'],
        intrinsic_discovery_steps=config['discovery_steps'], final_episodes=config['final_episodes'],
        baseline_result_sha256=digest(baseline / 'result.json'),
        original_reproduced=all(original[k] == reference['evaluation'][k] for k in original),
        original=original, intrinsic={k: result['evaluation'][k] for k in original},
        mean_difference={k: result['evaluation'][k]['mean_return'] - original[k]['mean_return'] for k in original})
    save_json(output / 'comparison.json', comparison)
    proof = dict(passed=True, physical_steps=result['physical_steps'], discovery_steps=result['discovery_steps'],
        reproduced_final_evaluations=True, native_policy_episodes=native['episodes'], native_policy_trajectories_match=True,
        original_reproduced=comparison['original_reproduced'], fresh_seed0_initialization_verified=True,
        frozen_rule_verified=True, frozen_reward_verified=True, same_agent_settings=True,
        policy_sha256=result['policy_sha256'], checkpoint_sha256=result['checkpoint_sha256'])
    save_json(output / 'verification.json', proof)
    render_report(output, discovery, baseline, comparison)
    print('FINAL_VERIFIED', json.dumps(proof), flush=True)


def render_report(output, discovery, baseline, comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config = json.loads((discovery / 'config.json').read_text())
    discovery_m = config['discovery_steps'] / 1e6
    lifetime_m = config['lifetime_steps'] / 1e6
    training_m = config['training_steps'] / 1e6
    lifetimes = config['lifetimes']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for directory, name in [(baseline, 'Original Disco103'), (output, 'Frozen learned intrinsic reward')]:
        rows = json.loads((directory / 'progress.json').read_text())
        xs = [r['physical_steps'] / 1e6 for r in rows]
        for ax, metric, label in zip(axes, ('mean_return', 'median_return'), ('Mean episode score', 'Median episode score')):
            ax.plot(xs, [r['evaluation'][metric] for r in rows], label=name)
            ax.set(xlabel='Fresh-agent training actions (millions)', ylabel=label); ax.grid(alpha=.2)
    for ax in axes: ax.legend()
    fig.suptitle(f"Asterix · seed {config['seed']} · {config['development_episodes']} development episodes · intrinsic discovery costs {discovery_m:g}M additional actions")
    fig.tight_layout(); fig.savefig(output / 'comparison.png', dpi=160); plt.close(fig)
    rows = []
    for mode in ('sampled', 'greedy'):
        a, b = comparison['original'][mode], comparison['intrinsic'][mode]
        rows.append(f"| {mode} | {a['mean_return']:.4f} | {b['mean_return']:.4f} | {a['median_return']:.1f} | {b['median_return']:.1f} |")
    report = f'''# Frozen Disco103 with learned intrinsic rewards on Asterix

The original published Disco103 architecture and weights remained frozen throughout.
Discovery trained only a reward LSTM64 and a lifetime-value LSTM64 across {lifetimes} sequential
fresh-agent lifetimes of exactly {lifetime_m:g}M physical actions each. Support, query and replay-warmup
actions all count; nonphysical reset slots do not. The last partial query closes each exact
lifetime budget. External rewards are inputs to the reward network and the outer objective;
the agent's entire reward channel is replaced by the generated scalar reward.

The final {discovery_m:g}M reward checkpoint was selected in advance. A fresh seed-0 agent then trained
for exactly {training_m:g}M actions with both the rule and reward weights frozen. Its initialization,
architecture, optimizer, learning rate, native environment, replay and evaluation settings
match the original baseline. Reward memory still evolves online across episodes.

| Policy | Original mean | Intrinsic mean | Original median | Intrinsic median |
|---|---:|---:|---:|---:|
''' + '\n'.join(rows) + f'''

Each row uses the same 256 reserved episode seeds. The original saved policy was evaluated
alongside the new policy. This is one final training seed, and neither episode variability nor
{lifetimes} discovery lifetimes establish variability across independent complete experiment runs.
The intrinsic method uses {discovery_m:g}M discovery plus {training_m:g}M final training actions; the original uses
{training_m:g}M training actions. This is a comparison at equal final-agent budgets, not equal total cost.

![Development curves](comparison.png)

Discovery uses ten differentiable agent updates per outer update, two actors, 28-step
collections, replay capacity 1024 and batch 64. Four 28-step query chunks follow adaptation;
their four deferred learner updates are included in the next ten-update window. This preserves
one learner update per full collection after warm-up, apart from the last four query updates.
Replay regenerates intrinsic rewards with current parameters, a 28-transition burn-in and a
detached stored starting memory. This is truncated history, not exact reconstruction of the
entire lifetime. Gradients stop at each ten-update boundary; the lifetime critic bootstraps
external returns across episode boundaries with discount 0.9999. Its discount horizon does
not provide exact credit assignment across the full {lifetime_m:g}M actions.

The discovery checkpoint retains both intrinsic networks and their optimizer states,
completed lifetime counters, and the seed schedule. Additional complete lifetimes can
continue from that checkpoint; freezing the reward for final-agent training does not
alter or erase the discovery checkpoint. Earlier comparisons remain separate artifacts.

Final scores reproduce from the saved model, and 32 sampled trajectories match direct native
MinAtar execution. Checkpoint selection never used the reserved final scores. Native Asterix
retains all six actions, sticky probability 0.1, difficulty ramping and native termination.

[Comparison data](comparison.json) · [Verification](verification.json) · [Configuration](config.json)
'''
    (output / 'REPORT.md').write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'output', 'baseline'): parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--discovery', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--discovery-only', action='store_true')
    args = parser.parse_args()
    assert jax.devices()[0].platform == 'gpu'
    config = json.loads(args.config.read_text())
    if args.preflight: preflight(config, args.output, args.baseline)
    elif args.discovery_only: verify_discovery(config, args.discovery)
    else: verify_final(config, args.output, args.discovery, args.baseline)


if __name__ == '__main__': main()
