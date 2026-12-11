"""Verify release fidelity and measure policy inactivity on held-out Sokoban."""
import importlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.runner import save_json
from disco_experiments.release_train import json_value
from disco_experiments.sokoban_env import DiscoSokoban, prepare_data


def behaviour(env, agent):
    def evaluate(params, key, greedy):
        key, ekey, akey = jax.random.split(key, 3)
        state, ts = env.reset_ids(ekey, jnp.arange(env.batch_size))
        actor = agent.initial_actor_state(akey)

        def step(carry, rng):
            state, ts, actor = carry
            ats, actor = agent.actor_step(params, rng, ts, actor)
            probs = jax.nn.softmax(ats.logits)
            actions = jnp.where(greedy, jnp.argmax(ats.logits, -1), ats.actions)
            active = ~state.last
            new, ts = env.step(state, actions)
            unchanged = jnp.all(new.board.variable_grid == state.board.variable_grid, axis=(1, 2))
            entropy = -(probs * jnp.log(jnp.maximum(probs, 1e-20))).sum(-1)
            metrics = dict(active=active, entropy=entropy * active,
                blocked=unchanged & active, action_counts=jax.nn.one_hot(actions, 4) * active[:, None],
                policy_probability=probs * active[:, None])
            return (new, ts, actor), metrics

        (_, _, _), metrics = jax.lax.scan(step, (state, ts, actor), jax.random.split(key, 120))
        count = metrics['active'].sum()
        return dict(entropy_nats=metrics['entropy'].sum()/count,
            no_board_change_fraction=metrics['blocked'].sum()/count,
            action_fraction=metrics['action_counts'].sum((0, 1))/count,
            mean_policy_probability=metrics['policy_probability'].sum((0, 1))/count)
    return jax.jit(evaluate)


def audit(directory='results/sokoban'):
    output = Path(directory)
    config = json.loads((output/'manifest.json').read_text())['config']
    data, _ = prepare_data('data/boxoban', config['train_levels'], config['validation_levels'])
    env = DiscoSokoban(data['valid'], config['validation_levels'], eval_mode=True)
    settings = official.get_settings_disco()
    settings.learning_rate = config['learning_rate']
    agent = official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=settings, batch_axis_name=None)
    recorded = json.loads((output/'agent_settings.json').read_text())
    assert json.loads(json.dumps(settings.to_dict(),default=json_value)) == recorded
    with (output/'policy.pkl').open('rb') as f:
        trained = pickle.load(f)['learner']
    lkey = jax.random.split(jax.random.PRNGKey(config['seed']), 4)[0]
    initial = jax.jit(agent.initial_learner_state)(lkey)
    evaluator = behaviour(env, agent)
    metrics = {}
    for label, learner in [('initial', initial), ('trained', trained)]:
        metrics[label] = {}
        for name, greedy in [('sampled', False), ('greedy', True)]:
            values = jax.device_get(evaluator(learner.params, jax.random.PRNGKey(88000+config['seed']), greedy))
            metrics[label][name] = {k:np.asarray(v).tolist() for k,v in values.items()}
    s, ts = env.reset_ids(jax.random.PRNGKey(1), jnp.arange(env.batch_size))
    ats, _ = agent.actor_step(trained.params, jax.random.PRNGKey(2), ts,
        agent.initial_actor_state(jax.random.PRNGKey(3)))
    shapes = {k:list(v.shape[1:]) for k,v in ats.agent_outs.items()}
    eta = load_disco103()
    expected, _ = jax.eval_shape(agent.update_rule.init_params, jax.random.PRNGKey(0))
    assert jax.tree.structure(expected) == jax.tree.structure(eta)
    assert all(a.shape == b.shape and a.dtype == b.dtype
               for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)))
    upstream = Path('vendor/disco_rl/disco_rl').resolve()
    installed = Path(importlib.import_module('disco_rl').__file__).parent
    verified = []
    for path in upstream.rglob('*.py'):
        relative = path.relative_to(upstream)
        assert path.read_bytes() == (installed/relative).read_bytes(), relative
        verified.append(str(relative))
    report = dict(released_source_files_verified=verified,disco103_sha256=weight_sha256(),
        full_release_settings_match=True,output_shapes=shapes,rule_tensor_shapes_match=True,
        agent_parameter_count=sum(x.size for x in jax.tree.leaves(trained.params)),
        finite_learner=all(np.isfinite(x).all() for x in jax.tree.leaves(trained)),
        meta_memory_changed=any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(initial.meta_state),jax.tree.leaves(trained.meta_state))),
        meta_rnn_changed=any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(initial.meta_state['rnn_state']),jax.tree.leaves(trained.meta_state['rnn_state']))),
        behaviour=metrics,action_order=['up','right','down','left'],
        fidelity='Exact released example agent and Disco103 rule; published Sokoban-specific backbone not released or fully specified.',
        paper_table6=dict(environment_steps=200000000,frame_stacking=4,batch_size=96,tpu_cores=8,
            replay_fraction=.9,replay_buffer_size=880000,unroll_length=29,learning_rate=.0003,
            learning_rate_schedule='cosine to zero',weight_decay=.1,discount=.997),
        caveat='A one-seed 1M-step MLP pilot cannot establish Disco103 Sokoban performance.')
    assert report['finite_learner'] and report['meta_memory_changed'] and report['meta_rnn_changed']
    save_json(output/'architecture_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='released_source_files_verified'},indent=2),flush=True)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',default='results/sokoban')
    audit(parser.parse_args().directory)
