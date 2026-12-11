"""Compare trained action probabilities at the same states with a fatal push available."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_credit_trace import observations
from diagnostics.sokoban_early_eval import read_policy
from diagnostics.sokoban_solvable_credit import graph
from disco_experiments.sokoban_train import build_agent


def reference_states():
    ids, successors, distance = graph()
    with np.load('results/q_audit/fixed_initial__seed0/trajectories.npz') as data:
        actions = data['actions']
        valid = data['first_episode_valid']
        success = data['first_episode_success']
    assert len(success) == 512
    history = np.zeros((len(success), 4), np.int32)
    candidates = []
    for t, taken in enumerate(actions):
        current = history[:, -1]
        successors_here = successors[current]
        fatal = distance[successors_here] == 10**6
        # Exclude positions already lost, or with insufficient time to solve.
        at_risk = valid[t] & (distance[current] <= 120-t) & fatal.any(axis=1)
        if at_risk.any():
            candidates.append(history[at_risk].copy())
        dest = np.where(valid[t],successors_here[np.arange(len(success)),taken],current)
        history = np.column_stack((history[:,1:],dest))
    np.testing.assert_array_equal(distance[history[:,-1]]==0,success)
    unique, counts = np.unique(np.concatenate(candidates),axis=0,return_counts=True)
    keys = list(ids)
    frame_ids, inverse = np.unique(unique,return_inverse=True)
    frames = np.stack([observations([keys[i]])[0,...,-4:] for i in frame_ids])
    stacked = frames[inverse.reshape(unique.shape)].transpose(0,2,3,1,4).reshape(-1,10,10,16)
    current = unique[:,-1]
    return stacked, distance[successors[current]] == 10**6, counts


def run(root, seed):
    obs, fatal, counts = reference_states()
    env = DiagnosticEnv(fixed_board(2),2,num_boxes=2)
    agent = build_agent(env,{'learning_rate':.0003})
    key = jax.random.split(jax.random.PRNGKey(seed),4)[1]
    models = {'initial':jax.jit(agent.initial_learner_state)(key).params}
    for name in ('early','control'):
        path = next((root/name).glob(f'*__seed{seed}__*/policy.pkl'))
        models[name] = read_policy(path)
    @jax.jit
    def policy(params, frames):
        logits = agent._network.one_step(params,{}, {'observation':frames},jnp.zeros(frames.shape[0],bool))[0]['logits']
        return jax.nn.softmax(logits)
    results = {}
    for name, params in models.items():
        pi = np.concatenate([np.asarray(policy(params,obs[i:i+128])) for i in range(0,len(obs),128)])
        np.testing.assert_allclose(pi.sum(axis=1),1,atol=1e-6)
        results[name] = float(np.average((pi*fatal).sum(axis=1),weights=counts))
    result = dict(seed=seed,unique_histories=len(counts),decisions=int(counts.sum()),
                  fixed_observation_source='512 archived untrained seed-0 first episodes',
                  probability_of_irrecoverable_action=results,
                  uniform=float(np.average(fatal.sum(axis=1)/4,weights=counts)))
    save(root/'choices'/f'seed{seed}.json',result)
    print(seed,results,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('results/sokoban_early_stop'))
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    run(args.root,args.seed)
