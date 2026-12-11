"""Play one fixed two-box puzzle with a saved Disco learner, printing each move."""
import argparse
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
from disco_experiments.sokoban_train import build_agent
from diagnostics.disco import center_training_walls
from diagnostics.env import DiagnosticEnv, boards_for


def play(folder, seed, sampled):
    boards, _, boxes = boards_for('fixed_two')
    env = DiagnosticEnv(boards,1,num_boxes=boxes,eval_mode=True)
    agent = build_agent(env,{'learning_rate':.0003})
    config = json.loads((folder/'result.json').read_text())['config']
    if config['encoder'] == 'mlp_center_walls':
        center_training_walls(agent,boards)
    elif config['encoder'] not in ('original_mlp512x512','mlp'):
        raise ValueError('This command supports the MLP variants only')
    if config.get('inference_only'):
        with (folder/'inference_params.pkl').open('rb') as handle:
            params = jax.device_put(pickle.load(handle))
    else:
        with (folder/'policy.pkl').open('rb') as handle:
            params = jax.device_put(pickle.load(handle).params)
    @jax.jit
    def act(obs, key):
        logits = agent._network.one_step(params,{},obs,jnp.zeros(1,bool))[0]['logits']
        return jax.random.categorical(key,logits).astype(jnp.int32) if sampled else jnp.argmax(logits,-1).astype(jnp.int32)
    step = jax.jit(env.step)
    key = jax.random.PRNGKey(seed)
    key, reset_key = jax.random.split(key)
    state, ts = jax.jit(env.reset)(reset_key)
    trace = []
    while not bool(state.last[0]):
        key, action_key = jax.random.split(key)
        action = act(ts.observation,action_key)
        state,ts = step(state,action)
        trace.append(('up','right','down','left')[int(action[0])])
    print(json.dumps(dict(policy=str(folder),actions=trace,solved=bool(state.solves[0]),
                          external_return=float(state.return_sum[0]),steps=int(state.steps[0])),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--sampled',action='store_true')
    args = parser.parse_args()
    play(args.folder,args.seed,args.sampled)
