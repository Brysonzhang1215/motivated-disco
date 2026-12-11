"""Paired original-environment evaluation for the early-deadlock experiment."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest

from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.sokoban_early_terminal import DeadlockTrainingEnv
from disco_experiments.sokoban_train import build_agent


def scorer(boards, agent, deadlock=None):
    env = DiagnosticEnv(boards, 128, num_boxes=2, eval_mode=True)
    @jax.jit
    def evaluate(params, key, greedy):
        key, reset_key = jax.random.split(key)
        state, timestep = env.reset_ids(reset_key, jnp.arange(128) % len(boards[0]))
        def step(carry, action_key):
            state, timestep = carry
            logits = agent._network.one_step(params, {}, timestep.observation, jnp.zeros(128, bool))[0]['logits']
            action = jnp.where(greedy, jnp.argmax(logits, -1),
                               jax.random.categorical(action_key, logits)).astype(jnp.int32)
            new, ts = env.step(state, action)
            stuck = jax.vmap(deadlock)(state.board) & ~state.last if deadlock else jnp.zeros(128, bool)
            return (new, ts), stuck
        (final, _), stuck = jax.lax.scan(step, (state, timestep), jax.random.split(key, 120))
        return final.solves, final.return_sum, final.episode_max_boxes, final.steps, stuck.sum(axis=0)
    return evaluate


def read_policy(path):
    with path.open('rb') as handle:
        return jax.device_put(pickle.load(handle).params)


def compare(old, new):
    gained = int(np.count_nonzero(new & ~old))
    lost = int(np.count_nonzero(old & ~new))
    return dict(gained=gained,lost=lost,episodes=len(new),difference_pp=100*(gained-lost)/len(new),
                exact_p=float(binomtest(gained,gained+lost).pvalue) if gained+lost else 1.)


def run(root, seed):
    fixed, _, _ = boards_for('fixed_two')
    _, held_out, _ = boards_for('randomized_two')
    detector = DeadlockTrainingEnv(fixed,1).core.irrecoverable
    agent = build_agent(DiagnosticEnv(fixed,2,num_boxes=2),{'learning_rate':.0003})
    initial = jax.jit(agent.initial_learner_state)(jax.random.split(jax.random.PRNGKey(seed),4)[1])
    models = {'initial':initial.params}
    sources = {}
    for name in ('control','early'):
        folders = list((root/name).glob(f'*__seed{seed}__*'))
        if len(folders)!=1:
            raise ValueError(f'Expected one {name} folder for seed {seed}')
        folder = folders[0]
        result = json.loads((folder/'result.json').read_text())
        if not result['completed']:
            raise ValueError(f'Unfinished run at {folder}')
        models[name] = read_policy(folder/'policy.pkl')
        sources[name] = dict(folder=str(folder),steps=result['history'][-1]['steps'],updates=result['history'][-1]['updates'])
        if name=='early':
            models['early870'] = read_policy(folder/'matched_870_policy.pkl')
    # If a control endpoint differs from 870, report actual counts instead of claiming equality.
    fixed_score = scorer(fixed,agent,detector)
    random_score = scorer(held_out,agent)
    cohorts = {}
    for task, score, banks in [('fixed',fixed_score,8),('held_out',random_score,4)]:
        outcomes = {}
        summaries = {}
        for label, params in models.items():
            draws = [score(params,jax.random.fold_in(jax.random.PRNGKey(730800+i),seed),False)
                     for i in range(banks)]
            solves, returns, boxes, steps, dead_steps = [np.concatenate(x) for x in zip(*draws)]
            np.testing.assert_array_equal(returns, solves*10)
            outcomes[label] = solves.astype(bool)
            greedy = score(params,jax.random.PRNGKey(730799),True)[0]
            summaries[label] = dict(solved=int(solves.sum()), episodes=len(solves), sampled=float(solves.mean()),
                                    greedy=float(greedy.mean()), external_return=float(returns.mean()),
                                    mean_max_boxes=float(boxes.mean()))
            if task=='fixed':
                summaries[label]['irrecoverable_origin_fraction'] = float(dead_steps.sum()/steps.sum())
        contrasts = {f'{first}_to_{second}':compare(outcomes[first],outcomes[second])
                     for first,second in [('initial','early'),('initial','control'),('control','early'),('control','early870')]}
        cohorts[task] = dict(models=summaries,contrasts=contrasts)
    save(root/'evaluation'/f'seed{seed}.json',dict(seed=seed,sources=sources,cohorts=cohorts))
    print('ORIGINAL_EVAL', seed,{k:v['solved'] for k,v in cohorts['fixed']['models'].items()},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('results/sokoban_early_stop'))
    parser.add_argument('--seed',type=int,required=True)
    args = parser.parse_args()
    run(args.root,args.seed)
