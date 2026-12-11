"""Execute the pinned upstream evaluation notebook on its default Catch task.

Only Colab installation/download commands and logging are adapted. The notebook's
agent, environment, pmap, replay, RNGs and training loop are executed as supplied.
"""
import difflib
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'official_catch_notebook'
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/disco-official-catch-mpl')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notebook = ROOT / 'vendor/disco_rl/colabs/eval.ipynb'
    weights = ROOT / 'vendor/disco_rl/disco_rl/update_rules/weights/disco_103.npz'
    cells = json.loads(notebook.read_text())['cells']
    namespace = dict(__name__='official_catch_notebook')
    changes = []
    start = time.monotonic()
    for index in range(1, 8):
        original = ''.join(cells[index]['source'])
        code = '\n'.join(line for line in original.split('\n') if not line.startswith('!'))
        code = code.replace("f'/content/{disco_103_fname}'", repr(str(weights)))
        if index == 6:
            # Preserve initial parameters for an independent before/after eval.
            code = code.replace('# Parallelise training across all available devices.',
                'initial_params = jax.device_get(learner_state.params)\n\n# Parallelise training across all available devices.')
            # Avoid retaining gigabytes of per-transition targets: only scalar
            # metrics are used by the notebook's plotting cell. No update changes.
            code = code.replace('all_metrics.append(jax.device_get(metrics))',
                "all_metrics.append(jax.device_get({k: v for k, v in metrics.items() if k != 'meta_out'}))")
        changes.extend(difflib.unified_diff(original.splitlines(True), code.splitlines(True),
            fromfile=f'upstream/cell{index}', tofile=f'executed/cell{index}'))
        (OUT / 'notebook_changes.diff').write_text(''.join(changes))
        print(f'Executing upstream cell {index}', flush=True)
        exec(compile(code, f'{notebook}:cell{index}', 'exec'), namespace)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from disco_rl import agent as agent_lib
    import matplotlib.pyplot as plt

    df = namespace['df']
    df.to_csv(OUT / 'training.csv', index=False)
    learner = jax.tree.map(lambda x: x[0], namespace['learner_state'])
    with (OUT / 'learner.pkl').open('wb') as handle:
        pickle.dump(jax.device_get(learner), handle, protocol=pickle.HIGHEST_PROTOCOL)
    env = namespace['get_env'](64)
    evaluator = agent_lib.Agent(agent_settings=namespace['agent_settings'],
        single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), batch_axis_name=None)

    @jax.jit
    def evaluate(params, key):
        key, env_key, actor_key = jax.random.split(key, 3)
        es, ts = env.reset(env_key)
        actor = evaluator.initial_actor_state(actor_key)
        def step(carry, key):
            es, ts, actor = carry
            ats, actor = evaluator.actor_step(params, key, ts, actor)
            es, ts = env.step(es, ats.actions)
            return (es, ts, actor), (ts.reward, ts.step_type)
        _, (rewards, endings) = jax.lax.scan(step, (es, ts, actor),
            jax.random.split(key, 7 * 16))
        return jnp.array([(rewards > 0).sum(), (endings == 2).sum()])

    evaluations = {}
    for name, params in [('initial', namespace['initial_params']), ('trained', learner.params)]:
        catches, episodes = map(int, np.asarray(evaluate(params, jax.random.PRNGKey(20261115))))
        assert episodes == 1024
        evaluations[name] = dict(catches=catches, episodes=episodes, catch_rate=catches / episodes)
        print(name, evaluations[name], flush=True)
    change = float(np.sqrt(sum(np.square(np.asarray(a) - np.asarray(b)).sum()
        for a, b in zip(jax.tree.leaves(namespace['initial_params']), jax.tree.leaves(learner.params)))))
    result = dict(completed=True, notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        upstream_commit='9059a29f7121d60948f25ef165e08e050e9399c8',
        jax_version=jax.__version__, devices=list(map(str, jax.devices())),
        iterations=namespace['num_steps'], learner_updates=len(namespace['all_metrics']),
        environment_steps=int(namespace['total_steps']),
        task=dict(name='Catch', rows=8, columns=8), learning_rate=.01,
        all_learner_values_finite=all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(learner)),
        parameter_change_l2=change, evaluation=evaluations, wall_seconds=time.monotonic() - start)
    (OUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df.steps, (df.avg_returns + 1) / 2, alpha=.2, color='#5367de')
    ax.plot(df.steps, ((df.avg_returns + 1) / 2).rolling(50, min_periods=1).mean(), color='#3545b5')
    ax.set(xlabel='Environment steps', ylabel='Online catch rate', ylim=(0, 1.02),
        title='Original DeepMind Catch notebook · Disco103 · seed 0')
    fig.tight_layout()
    fig.savefig(OUT / 'learning_curve.png', dpi=160)
    before, after = evaluations['initial'], evaluations['trained']
    report = f'''# Original Disco103 Catch notebook

Executed the pinned DeepMind `colabs/eval.ipynb` on its default 8×8 Catch task.
Seed 0; original MLP512×512/action-LSTM128, frozen released Disco103 weights,
learning rate 0.01, batch 64, two actor streams, rollout length 29 and replay
capacity 1024. Completed 1,000 iterations and {result['learner_updates']} updates.

Independent sampled-policy evaluation over 1,024 episodes with the same fresh
evaluation RNG: **{before['catches']}/1024 ({before['catch_rate']:.1%}) before training →
{after['catches']}/1024 ({after['catch_rate']:.1%}) after training**.

All learner values finite: {result['all_learner_values_finite']}. Parameter change
L2: {change:.4f}. Runtime including imports and evaluation: {result['wall_seconds']:.1f}s.

Upstream source is unchanged. `notebook_changes.diff` records runtime changes:
use the local pinned installation/weight file, copy initial parameters and retain
scalar metrics instead of large per-transition target logs. Training math,
collection cadence, replay and hyperparameters are unchanged. Evaluation and
artifact saving are added after the notebook. This is one seed on Catch.

![Learning curve](learning_curve.png)
'''
    (OUT / 'REPORT.md').write_text(report)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
