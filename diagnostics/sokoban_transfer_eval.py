"""Evaluate an existing one-box learner directly on the original two-box task."""
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for

SOURCE = Path('results/diagnostics/extended/fixed_one__disco__mlp__0.0003__seed0__sparse__explicit/policy.pkl')
OUT = Path('results/sokoban_research')


def evaluate():
    with SOURCE.open('rb') as handle:
        learner = jax.device_put(pickle.load(handle))
    reports = {}
    for task in ('fixed_one','fixed_two','randomized_two'):
        _, boards, boxes = boards_for(task)
        agent = build_agent(DiagnosticEnv(boards,2,num_boxes=boxes), {'learning_rate':.0003})
        policy = lambda params, obs: agent._network.one_step(params,{},obs,jnp.zeros(obs['observation'].shape[0],bool))[0]['logits']
        score = evaluator(boards,boxes,policy,repeats=128 if task.startswith('fixed') else 1)
        key = jax.random.PRNGKey(528019)
        init_key = jax.random.split(jax.random.PRNGKey(0),4)[1]
        initial = jax.jit(agent.initial_learner_state)(init_key)
        reports[task] = {name:{mode:host(score(params,key,greedy)) for mode,greedy in [('sampled',False),('greedy',True)]} for name,params in [('initial',initial.params),('one_box',learner.params)]}
        print(task,{name:r['sampled']['success_rate'] for name,r in reports[task].items()},flush=True)
        save(OUT/'one_box_transfer.json', reports)


if __name__ == '__main__':
    evaluate()
