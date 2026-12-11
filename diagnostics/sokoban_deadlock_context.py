"""Vary the other 63 unrewarded streams around a fixed naturally successful stream."""
import pickle
from pathlib import Path

import jax
import numpy as np
from dm_env import specs
from disco_rl import agent as official, types
from disco_experiments.agents import load_disco103
from diagnostics.common import save
from diagnostics.q_trajectories import target_probe
from diagnostics.sokoban_credit_trace import episode_states, observations
from diagnostics.sokoban_credit_update import load_batch
from diagnostics.sokoban_solvable_credit import graph


def pool(data, ids, distance):
    # Every context is from the same clock window of a still-running first
    # episode. All 28 transitions have zero reward and nonterminal discounts.
    t = 28
    candidates = np.flatnonzero(data['first_episode_valid'][t+29])
    pools = {'solvable':[], 'stuck':[]}
    frames = {}
    for b in candidates:
        states, _, _, _ = episode_states(data['actions'][:t+29,b])
        start, end = (distance[ids[states[i]]] for i in (t,t+28))
        if start > 120-t and start < 10**6:
            continue
        if start >= 10**6:
            group = 'stuck'
        elif end <= 120-t-28:
            group = 'solvable'
        else:
            continue
        frames[b] = observations(states[t-3:t+29])[3:]
        pools[group].append(b)
    return pools, frames


def with_context(focal, slot, columns, frames, data):
    # Slot zero always holds the same original focal stream in both arms.
    def combine(one, others):
        return np.concatenate((one[:,slot:slot+1], others),axis=1)
    obs = combine(focal.observations['observation'], np.stack([frames[c] for c in columns],axis=1))
    t = slice(28,57)
    actions = combine(focal.actions, data['actions'][t,columns])
    logits = combine(focal.logits, data['pi_logits'][t,columns])
    shape = (29,len(columns))
    rewards = combine(focal.rewards, np.zeros(shape,focal.rewards.dtype))
    discounts = combine(focal.discounts,np.ones(shape,focal.discounts.dtype))
    return types.ActorRollout(observations={'observation':obs},actions=actions,rewards=rewards,
                              discounts=discounts,agent_outs={'logits':logits},logits=logits,states={})


def run():
    ids, _, distance = graph()
    agent = official.Agent(single_observation_spec={'observation':specs.Array((10,10,16),np.float32)},
                           single_action_spec=specs.BoundedArray((),np.int32,0,3),
                           agent_settings=official.get_settings_disco(),batch_axis_name=None)
    probe = target_probe(agent,load_disco103())
    reports = []
    for seed in range(3):
        source = Path('results/recovery/sokoban_native50k_source')/f'fixed_two__fresh0__seed{seed}'
        with (source/'policy.pkl').open('rb') as handle:
            learner = jax.device_put(pickle.load(handle))
        folder = Path('results/q_audit')/f'fixed_original50k__seed{seed}'
        with np.load(folder/'trajectories.npz') as archive:
            data = {k:archive[k] for k in ('actions','pi_logits','first_episode_valid','first_episode_success')}
        pools, frames = pool(data, ids, distance)
        batch = load_batch(folder/'sample_batch.npz')
        source_episodes = np.flatnonzero(data['first_episode_success'][:64] & (data['first_episode_valid'][:,:64].sum(0)<=28))
        for slot in source_episodes:
            length = int(data['first_episode_valid'][:,slot].sum())
            actions = data['actions'][:length,slot]
            _, _, kept, solved = episode_states(actions)
            assert solved and batch.rewards[length,slot] == 10
            for draw in range(3):
                for context in ('stuck','solvable'):
                    rng = np.random.default_rng(628911+100*seed+draw)
                    chosen = rng.choice(pools[context],63,replace=False)
                    experimental = with_context(batch,slot,chosen,frames,data)
                    result = jax.device_get(probe(learner,experimental,jax.random.PRNGKey(0)))
                    idx = (kept,0,actions[kept])
                    lift = np.log(result['pi_hat'][idx])-np.log(result['pi'][idx])
                    assert np.isfinite(lift).all()
                    reports.append(dict(seed=seed,episode=int(slot),context=context,draw=draw,
                                        eligible_windows=len(pools[context]), setup_lift=float(lift[:-1].mean()),
                                        final_lift=float(lift[-1]),reconstructed_behavior_max_error=float(result['behaviour_logit_max_error'])))
        print(seed, {k:len(v) for k,v in pools.items()}, flush=True)
    save(Path('results/sokoban_research/deadlock_context.json'),reports)


if __name__ == '__main__':
    run()
