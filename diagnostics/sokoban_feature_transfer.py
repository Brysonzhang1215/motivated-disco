"""Use the saved fixed-puzzle PPO actor to isolate representation and readout."""
import argparse
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.agents import weight_sha256
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.sokoban_credit_update import digest

DONOR = Path('results/diagnostics/extended/fixed_two__ppo__seed0/policy.pkl')
POLICY_HEAD = 'mlp/~_head_pass/torso_head/~/linear_0'


def transplant(learner, donor, include_policy=False):
    params = dict(learner.params)
    mapping = {f'mlp/~_embedding_pass/torso/~/linear_{i}':f'mlp/~/linear_{i}' for i in range(2)}
    if include_policy:
        mapping[POLICY_HEAD] = 'policy'
    for destination, source in mapping.items():
        for leaf in ('w','b'):
            assert params[destination][leaf].shape == donor[source][leaf].shape
        params[destination] = donor[source]
    return learner.replace(params=params,meta_state=dict(learner.meta_state,target_params=params))


def check(out):
    from disco_experiments.release_train import atomic_pickle
    fixed, _, boxes = boards_for('fixed_two')
    _, held_out, _ = boards_for('randomized_two')
    agent = build_agent(DiagnosticEnv(fixed,2,num_boxes=boxes),{'learning_rate':.0003})
    key = jax.random.PRNGKey(483021)
    initial = jax.jit(agent.initial_learner_state)(jax.random.split(jax.random.PRNGKey(0),4)[1])
    with DONOR.open('rb') as handle:
        donor = pickle.load(handle)
    learner = transplant(initial,donor,include_policy=True)
    def native(p,x):
        return agent._network.one_step(p,{},x,jnp.zeros(x['observation'].shape[0],bool))[0]['logits']
    def original(p,x):
        layer = lambda x,k: x@p[k]['w']+p[k]['b']
        h = jax.nn.relu(layer(x['observation'].reshape((len(x['observation']),-1)), 'mlp/~/linear_0'))
        return layer(layer(h,'mlp/~/linear_1'),'policy')
    reports = {}
    for task, boards, repeats in [('fixed_two',fixed,128),('held_out_two',held_out,1)]:
        env = DiagnosticEnv(boards,128,num_boxes=boxes)
        _, ts = jax.jit(env.reset_ids)(key,jnp.arange(128)%len(boards[0]))
        np.testing.assert_allclose(native(learner.params,ts.observation),original(donor,ts.observation),atol=3e-5,rtol=1e-5)
        score = evaluator(boards,boxes,native,repeats=repeats)
        reports[task] = {label:host(score(learner.params,key,greedy)) for label,greedy in [('sampled',False),('greedy',True)]}
    report=dict(config=dict(task='fixed_two',encoder='mlp',seed=0,learning_rate=.0003,initialization='PPO torso and actor head; zero Disco updates'),completed=True,source=str(DONOR), donor_sha256=digest(DONOR),disco_weights=weight_sha256(),scores=reports)
    out.mkdir(parents=True,exist_ok=True)
    atomic_pickle(out/'policy.pkl',jax.device_get(learner))
    save(out/'result.json',report)
    print([(k,r['sampled']['success_rate']) for k,r in reports.items()],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/sokoban_research/ppo_actor_handoff'))
    check(parser.parse_args().out)
