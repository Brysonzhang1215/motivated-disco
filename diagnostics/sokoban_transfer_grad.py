"""Compare full and policy-only updates on discarded copies of a transferred actor."""
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_experiments.agents import load_disco103
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import kl, save
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.q_trajectories import compact_collector
from diagnostics.sokoban_credit_trace import episode_states, observations


def run():
    root = Path('results/sokoban_research')
    env = DiagnosticEnv(fixed_board(2),64,num_boxes=2)
    agent = build_agent(env,{'learning_rate':.0003})
    eta = load_disco103()
    collect = compact_collector(env,agent)
    actions = jnp.array([1,3,2,2,1])
    states, _, _, solved = episode_states(actions)
    assert solved
    obs = {'observation':jnp.asarray(observations(states)[:-1])}
    def path(p):
        logits = agent._network.one_step(p,{},obs,jnp.zeros(5,bool))[0]['logits']
        return jax.nn.log_softmax(logits)[jnp.arange(5),actions].sum()
    @jax.jit
    def probe(learner,batch,key):
        full,_,logs = agent.learner_step(key,batch,learner,{},eta,False)
        meta = logs['meta_out']
        params = learner.params
        def policy_loss(p):
            output,_ = agent.unroll_net(p,{},batch)
            mask = batch.discounts[:-1]
            return (kl(meta['pi'],output['logits'][:-1])*mask).sum()/mask.sum()
        grad_policy = jax.grad(policy_loss)(params)
        grad_full = jax.grad(lambda p:agent._loss(p,{},learner.meta_state,batch,meta,False)[0])(params)
        zero = jax.tree.map(jnp.zeros_like,grad_full)
        def apply(grads):
            change, _ = agent._optimizer.update(grads,learner.opt_state,params)
            return optax.apply_updates(params,change)
        rebuilt = apply(grad_full)
        result = dict(full_equivalence=optax.global_norm(jax.tree.map(jnp.subtract,full.params,rebuilt)),
                      solving_transitions=(batch.rewards[1:]>0).sum(),path_logp=path(params))
        for label,grad in [('full',grad_full),('policy',grad_policy),
                           ('other',jax.tree.map(jnp.subtract,grad_full,grad_policy)),('momentum_only',zero)]:
            updated = apply(grad)
            torso = {k:v for k,v in grad.items() if '/~_embedding_pass/torso/' in k}
            only_torso = {k:(updated[k] if k in torso else v) for k,v in params.items()}
            result[label+'_torso_gradient_norm'] = optax.global_norm(torso)
            result[label+'_torso_path_logp_change'] = path(only_torso)-path(params)
            result[label+'_all_path_logp_change'] = path(updated)-path(params)
        return result
    rows = []
    for folder in [root/'ppo_actor_handoff', next((root/'actor10k').glob('fixed_two*'))]:
        with (folder/'policy.pkl').open('rb') as handle:
            learner = jax.device_put(pickle.load(handle))
        for draw in range(3):
            k1,k2,k3 = jax.random.split(jax.random.PRNGKey(809030+draw),3)
            state,ts = jax.jit(env.reset)(k1)
            _,_,_,batch = collect(learner.params,{},state,ts,k2)
            record = {k:float(v) for k,v in probe(learner,batch,k3).items()}
            assert np.isfinite(list(record.values())).all() and record['full_equivalence'] < 3e-5
            rows.append(dict(source=str(folder),draw=draw,**record))
        print(folder,rows[-1],flush=True)
    save(root/'transfer_gradients.json',rows)


if __name__ == '__main__':
    run()
