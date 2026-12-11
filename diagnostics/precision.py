"""Quantify compiler-level differences before choosing any regression tolerance."""
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.agents import load_disco103
from disco_experiments.sokoban_train import build_agent
from diagnostics.env import DiagnosticEnv,fixed_board
from diagnostics.audit import oracle_rollout
from diagnostics.disco import instrument
from diagnostics.common import save
agent=build_agent(DiagnosticEnv(fixed_board(1),1,num_boxes=1),{'learning_rate':.0003});eta=load_disco103()
l=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0));b=oracle_rollout(agent,l,DiagnosticEnv(fixed_board(1),1,num_boxes=1),[1]);key=jax.random.PRNGKey(9)
original=jax.jit(lambda l,b:agent.learner_step(rng=key,rollout=b,learner_state=l,agent_net_state={},update_rule_params=eta,is_meta_training=False)[0])(l,b)
measured,_=instrument(agent,eta)(l,b,{},key)
report={}
for name in ['params','opt_state','meta_state']:
 a=jax.tree.leaves(getattr(original,name));c=jax.tree.leaves(getattr(measured,name))
 differences=[np.asarray(x)-np.asarray(y) for x,y in zip(a,c)]
 report[name]=dict(max_absolute_error=max(float(np.abs(d).max()) for d in differences),
  difference_l2=float(np.sqrt(sum(float((d.astype(np.float64)**2).sum()) for d in differences))),
  reference_l2=float(np.sqrt(sum(float((np.asarray(x).astype(np.float64)**2).sum()) for x in a))))
print(report,flush=True);save('results/diagnostics/instrumentation_precision.json',report)
