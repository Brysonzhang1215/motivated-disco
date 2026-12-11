"""Independently evaluate fixed-board training checkpoints and their initialization."""
import argparse
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.disco import center_training_walls
from diagnostics.env import DiagnosticEnv, boards_for


def evaluate(folder, output):
    folder = Path(folder)
    config = json.loads((folder/'result.json').read_text())['config']
    fixed, _, boxes = boards_for('fixed_two')
    _, held_out, _ = boards_for('randomized_two')
    agent = build_agent(DiagnosticEnv(fixed,2,num_boxes=boxes), {'learning_rate':.0003})
    if config['encoder'] == 'mlp_center_walls':
        center_training_walls(agent, fixed)
    elif config['encoder'] not in ('mlp','original_mlp512x512'):
        raise ValueError(f"Unsupported encoder {config['encoder']}")
    with (folder/'policy.pkl').open('rb') as handle:
        model = jax.device_put(pickle.load(handle))
    seed = config['seed']
    init_key = jax.random.split(jax.random.PRNGKey(seed), 4)[1]
    initial = jax.jit(agent.initial_learner_state)(init_key)
    if config.get('initialization') in ('PPO torso only; fresh Disco heads','PPO torso and policy head'):
        from diagnostics.sokoban_feature_transfer import transplant
        with Path(config['donor']).open('rb') as handle:
            initial = transplant(initial, pickle.load(handle),include_policy=config['initialization']=='PPO torso and policy head')
    def policy(params, obs):
        reset = jnp.zeros(obs['observation'].shape[0],bool)
        return agent._network.one_step(params,{},obs,reset)[0]['logits']
    reports = {}
    for task, boards, repeats in [('fixed_two',fixed,128),('held_out_two',held_out,1)]:
        score = evaluator(boards,boxes,policy,repeats=repeats)
        keys = [jax.random.fold_in(jax.random.PRNGKey(381760+i),seed) for i in range(4)]
        rows = {}
        for label, params in [('initial', initial.params), ('trained',model.params)]:
            trials = [host(score(params,key)) for key in keys]
            rows[label] = dict(sampled_solves=sum(round(t['success_rate']*128) for t in trials),
                               episodes=512, sampled_success=np.mean([t['success_rate'] for t in trials]),
                               sampled_boxes=np.mean([t['boxes'] for t in trials]),
                               sampled_return=np.mean([t['external_return'] for t in trials]),
                               greedy_success=host(score(params,keys[0],True))['success_rate'])
        reports[task] = rows
    result = dict(source=str(folder),seed=seed,encoder=config['encoder'],metrics=reports)
    save(output,result)
    print(folder, [(t,r['trained']['sampled_solves']) for t,r in reports.items()],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.output)
