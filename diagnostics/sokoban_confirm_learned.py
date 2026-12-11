"""Confirm policies on paired, previously unused action draws and held-out boards."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp

from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for
from disco_experiments.agents import weight_sha256
from disco_experiments.sokoban_train import build_agent


def measure(paths, output):
    fixed, _, boxes = boards_for('fixed_two')
    _, held_out, _ = boards_for('randomized_two')
    agent = build_agent(DiagnosticEnv(fixed, 2, num_boxes=boxes), {'learning_rate': 3e-4})
    def policy(params, obs):
        reset = jnp.zeros(obs['observation'].shape[0], bool)
        return agent._network.one_step(params, {}, obs, reset)[0]['logits']
    scores = {'fixed': evaluator(fixed, boxes, policy, repeats=128),
              'held_out': evaluator(held_out, boxes, policy)}
    init = jax.jit(agent.initial_learner_state)
    for folder in paths:
        record = json.loads((folder/'result.json').read_text())
        config = record['config']
        assert config['weights_sha256'] == weight_sha256()
        seed = config['seed']
        first = init(jax.random.split(jax.random.PRNGKey(seed),4)[1]).params
        with (folder/'policy.pkl').open('rb') as handle:
            trained = jax.device_put(pickle.load(handle).params)
        with (folder/'policy.pkl').open('rb') as handle:
            sha = hashlib.file_digest(handle, 'sha256').hexdigest()
        report = dict(source=str(folder), seed=seed, checkpoint_sha256=sha, metrics={})
        for index,(task, score) in enumerate(scores.items()):
            key = jax.random.fold_in(jax.random.PRNGKey(863107+index),seed)
            rngs = [jax.random.fold_in(key, n) for n in range(8)]
            rows = {}
            for name,params in [('initial',first),('trained',trained)]:
                samples = [host(score(params, key)) for key in rngs]
                solves = sum(round(s['success_rate']*s['episodes']) for s in samples)
                episodes = sum(round(s['episodes']) for s in samples)
                greedy = host(score(params,rngs[0],True))
                rows[name] = dict(solves=solves, episodes=episodes, success=solves/episodes,
                                  greedy=greedy['success_rate'],
                                  success_by_bank=[round(s['success_rate']*s['episodes']) for s in samples],
                                  mean_return=sum(s['external_return'] for s in samples)/len(samples))
                assert abs(rows[name]['mean_return'] - 10*solves/episodes) < 1e-5
            report['metrics'][task] = rows
        save(output/folder.parent.name/(folder.name+'.json'),report)
        print(folder, {k:v['trained']['solves'] for k,v in report['metrics'].items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    measure(args.folders,args.out)
