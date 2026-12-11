"""Measure which part of a transferred actor carries its performance change."""
import argparse
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.sokoban_feature_transfer import POLICY_HEAD, transplant


def run(folder, before_checkpoint=None):
    with (folder/'policy.pkl').open('rb') as handle:
        after = jax.device_put(pickle.load(handle))
    config = json.loads((folder/'result.json').read_text())['config']
    seed = config['seed']
    boards, _, boxes = boards_for('fixed_two')
    agent = build_agent(DiagnosticEnv(boards,2,num_boxes=boxes),{'learning_rate':.0003})
    if before_checkpoint:
        with before_checkpoint.open('rb') as handle:
            before = jax.device_put(pickle.load(handle))
    else:
        with Path(config['donor']).open('rb') as handle:
            donor = pickle.load(handle)
        learner = jax.jit(agent.initial_learner_state)(jax.random.split(jax.random.PRNGKey(seed),4)[1])
        before = transplant(learner,donor,include_policy=True)
    def policy(p,obs):
        return agent._network.one_step(p,{},obs,jnp.zeros(obs['observation'].shape[0],bool))[0]['logits']
    evaluate = evaluator(boards,boxes,policy,repeats=128)
    counts = {}
    for torso, base in [('before',before.params),('after',after.params)]:
        for head, head_from in [('before',before.params),('after',after.params)]:
            params = {**base,POLICY_HEAD:head_from[POLICY_HEAD]}
            hits = 0
            for i in range(4):
                key = jax.random.fold_in(jax.random.PRNGKey(381760+i),seed)
                hits += round(128*host(evaluate(params,key))['success_rate'])
            counts[f'torso_{torso}_head_{head}'] = hits
    print(folder,counts,flush=True)
    save(folder/'actor_swap.json',dict(seed=seed,episodes=512,solves=counts,source=str(before_checkpoint or config['donor'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--before-checkpoint',type=Path)
    args = parser.parse_args()
    run(args.folder,args.before_checkpoint)
