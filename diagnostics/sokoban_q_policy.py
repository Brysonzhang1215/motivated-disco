"""Evaluate auxiliary Q ranking as an alternative action selector at inference."""
import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
from disco_rl.value_fns import value_utils
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for


def run(source, tag):
    evaluation_key = jax.random.PRNGKey(351973)
    boards, _, boxes = boards_for('fixed_two')
    agent = build_agent(DiagnosticEnv(boards, 2, num_boxes=boxes), {'learning_rate':.0003})
    def select(params, obs, head):
        outputs, _ = agent._network.one_step(params, {}, obs, jnp.zeros(obs['observation'].shape[0], bool))
        if head == 'pi':
            return outputs['logits']
        values = value_utils.get_values_from_net_outs(outputs['q'], categorical_value=True,
                                                      max_abs_value=300., nonlinear_transform=True)
        # Use ranks so that a common offset or rescaling of Q cannot affect actions.
        best = jax.nn.one_hot(jnp.argmax(values, axis=-1), 4)
        return jnp.log(.75 * best + .25 / 4)
    def scorer(head):
        return evaluator(boards, boxes, lambda p,o:select(p,o,head), repeats=256)
    evaluators = {name:scorer(name) for name in ('pi','q')}
    reports = []
    for seed in range(3):
        path = Path(source) / f'fixed_two__fresh0__seed{seed}' / 'policy.pkl'
        with path.open('rb') as handle:
            trained = jax.device_put(pickle.load(handle))
        init_key = jax.random.split(jax.random.PRNGKey(seed), 4)[1]
        untrained = jax.jit(agent.initial_learner_state)(init_key)
        key = jax.random.fold_in(evaluation_key, seed)
        for model, params in [('initial',untrained.params), ('trained',trained.params)]:
            results = {}
            for head, evaluate in evaluators.items():
                for mode, greedy in [('sampled',False), ('greedy',True)]:
                    results[head+'_'+mode] = host(evaluate(params,key,greedy))
            reports.append(dict(seed=seed,model=model,metrics=results))
            print(tag, seed, model, {k:v['success_rate'] for k,v in results.items()},flush=True)
    save(Path('results/sokoban_research')/f'q_policy_{tag}.json', reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',default='results/recovery/sokoban_native50k_source')
    parser.add_argument('--tag',default='50k')
    args = parser.parse_args()
    run(args.source, args.tag)
