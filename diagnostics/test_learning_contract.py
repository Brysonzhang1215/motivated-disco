"""Verify instrumentation and the CNN variant preserve the Disco interface."""
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.agents import load_disco103
from disco_experiments.sokoban_train import build_agent
from diagnostics.env import DiagnosticEnv,fixed_board
from diagnostics.networks import cnn_network
from diagnostics.audit import oracle_rollout
from diagnostics.disco import instrument

def test_instrumented_step_matches_original_parameters_and_meta_state():
    env=DiagnosticEnv(fixed_board(1),1,num_boxes=1)
    agent=build_agent(env,{'learning_rate':.0003});eta=load_disco103()
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    batch=oracle_rollout(agent,learner,env,[1]);key=jax.random.PRNGKey(9)
    original=jax.jit(lambda l,b:agent.learner_step(rng=key,rollout=b,learner_state=l,agent_net_state={},update_rule_params=eta,is_meta_training=False)[0])(learner,batch)
    measured,metrics=instrument(agent,eta)(learner,batch,{},key)
    # Additional metric outputs change XLA fusion/reduction choices. The isolated
    # precision audit measured max errors: params 2.46e-7, Adam 1.53e-6, meta 0.
    # Test state-specific absolute AND whole-tree relative bounds, not bit equality.
    for name,absolute,relative in [('params',1e-6,1e-6),('opt_state',2e-6,1e-4)]:
        a=jax.tree.leaves(getattr(original,name));b=jax.tree.leaves(getattr(measured,name))
        delta=[np.asarray(x,dtype=np.float64)-np.asarray(y,dtype=np.float64) for x,y in zip(a,b)]
        assert max(np.abs(x).max() for x in delta)<absolute
        error=np.sqrt(sum((x*x).sum() for x in delta))
        scale=np.sqrt(sum((np.asarray(x,dtype=np.float64)**2).sum() for x in a))
        assert error/max(scale,1e-12)<relative
    for a,b in zip(jax.tree.leaves(original.meta_state),jax.tree.leaves(measured.meta_state)):
        np.testing.assert_array_equal(a,b)
    assert bool(metrics['finite']) and float(metrics['actual_parameter_delta_norm'])>0

def test_cnn_has_identical_output_heads_and_receives_policy_gradient():
    env=DiagnosticEnv(fixed_board(2),1);agent=build_agent(env,{'learning_rate':.0003});agent._network=cnn_network(agent)
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0));_,ts=env.reset(jax.random.PRNGKey(1))
    def loss(params):
        out,_=agent._network.one_step(params,{},ts.observation,jnp.array([False]));return (out['logits']**2).sum(),out
    (value,out),grads=jax.jit(jax.value_and_grad(loss,has_aux=True))(learner.params)
    assert {k:v.shape[1:] for k,v in out.items()}==dict(logits=(4,),y=(600,),z=(4,600),q=(4,601),aux_pi=(4,4))
    conv=[x for k,v in grads.items() if 'conv' in k for x in v.values()]
    assert conv and all(np.isfinite(x).all() for x in conv) and any(np.any(x!=0) for x in conv)
