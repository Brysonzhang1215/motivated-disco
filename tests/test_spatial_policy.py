import disco_experiments
import jax
import numpy as np
from disco_experiments.agents import load_disco103
from disco_experiments.release_train import collect_fn
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.sokoban_train import build_agent
from disco_experiments.spatial_policy import spatial_network


def test_spatial_encoder_retains_heads_and_learns_with_full_frozen_rule():
    data,_=prepare_data('data/boxoban')
    env=make_env(data['train'],2,frame_stack=4)
    agent=build_agent(env,{'learning_rate':.0003})
    agent._network=spatial_network(agent,channels=(8,12,12,8))
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    actor=agent.initial_actor_state(jax.random.PRNGKey(1))
    state,ts=env.reset(jax.random.PRNGKey(2))
    _,_,_,rollout,_,_=collect_fn(env,agent,2)(learner.params,actor,state,ts,jax.random.PRNGKey(3))
    assert {k:v.shape[2:] for k,v in rollout.agent_outs.items()}==dict(logits=(4,),y=(600,),z=(4,600),q=(4,601),aux_pi=(4,4))
    eta=load_disco103()
    update=jax.jit(lambda learner:agent.learner_step(rng=jax.random.PRNGKey(4),
        rollout=rollout,learner_state=learner,agent_net_state=actor,
        update_rule_params=eta,is_meta_training=False)[0])
    updated=jax.device_get(update(learner))
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(updated))
    convolution_modules=[k for k,v in learner.params.items() if 'w' in v and np.ndim(v['w'])==4]
    assert len(convolution_modules)==20
    assert any(not np.array_equal(learner.params[k]['w'],updated.params[k]['w']) for k in convolution_modules)
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree.leaves(learner.meta_state['rnn_state']),jax.tree.leaves(updated.meta_state['rnn_state'])))
