"""Counterfactual rewards and gradient interference on discarded learner copies."""
import pickle
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import types
from disco_experiments.agents import load_disco103
from disco_experiments.sokoban_train import build_agent
from diagnostics.env import DiagnosticEnv,fixed_board
from diagnostics.audit import oracle_rollout
from diagnostics.common import save,kl,finite

def matched_rollout(agent,learner,env,prefix):
    s,ts=env.reset(jax.random.PRNGKey(123));actor={};records=[]
    for i in range(28):
        record,actor=agent.actor_step(learner.params,jax.random.fold_in(jax.random.PRNGKey(17),i),ts,actor)
        if i<len(prefix): record=record.replace(actions=jnp.array([prefix[i]],jnp.int32))
        records.append(record);s,ts=env.step(s,record.actions)
    record,_=agent.actor_step(learner.params,jax.random.PRNGKey(99),ts,actor);records.append(record)
    batch=types.ActorRollout.from_timestep(jax.tree.map(lambda *x:jnp.stack(x),*records))
    # Same T=28, B=64 learner shape; replicas intentionally isolate a successful
    # trajectory, and are not independent samples or a new training condition.
    return jax.tree.map(lambda x:jnp.repeat(x,64,axis=1),batch)

def probe():
    eta=load_disco103();reports=[]
    for task,n,actions in [('fixed_one',1,[1]),('fixed_two',2,[1,3,2,2,1])]:
        env=DiagnosticEnv(fixed_board(n),1,num_boxes=n);agent=build_agent(env,{'learning_rate':.0003})
        paths=[None]+sorted(Path('results/diagnostics').glob(f'{task}__disco__mlp__0.0003__seed0__sparse__explicit/policy.pkl'))
        for path in paths:
            if path:
                with path.open('rb') as f:learner=pickle.load(f)
                # Optimizer's scale only affects update evidence; match trained LR.
                lr=float(path.parent.name.split('__')[3]);agent=build_agent(env,{'learning_rate':lr})
            else:learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
            batch=matched_rollout(agent,learner,env,actions)
            success_index=len(actions)-1
            def compute(learner,batch,reward_scale):
                outputs,_=agent.unroll_net(learner.params,{},batch)
                inputs=types.UpdateRuleInputs(observations=batch.observations,actions=batch.actions,rewards=batch.rewards[1:]*reward_scale,
                    is_terminal=batch.discounts[1:]==0,behaviour_agent_out=batch.agent_outs,agent_out=outputs,value_out=None)
                meta,_=agent.update_rule.unroll_meta_net(eta,learner.params,{},learner.meta_state,inputs,
                    agent.settings.hyper_params.to_dict(),agent._network.unroll,jax.random.PRNGKey(0))
                mask=batch.discounts[:-1];den=jnp.maximum(mask.sum(),1.)
                def loss(p,which):
                    outs,_=agent.unroll_net(p,{},batch)
                    if which==0:return (kl(jax.lax.stop_gradient(meta['pi']),outs['logits'][:-1])*mask).sum()/den
                    if which==1:return agent._loss(p,{},learner.meta_state,batch,meta,False)[0]
                    l=jax.nn.log_softmax(outs['logits'][success_index]);return l[0,actions[-1]]
                pg=jax.grad(loss)(learner.params,0);fg=jax.grad(loss)(learner.params,1);sg=jax.grad(loss)(learner.params,2)
                dot=lambda a,b:sum(jnp.vdot(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
                updates,_=agent._optimizer.update(fg,learner.opt_state,learner.params)
                new=optax.apply_updates(learner.params,updates)
                newout,_=agent.unroll_net(new,{},batch)
                selected=lambda x:jax.nn.softmax(x)[0,actions[-1]]
                return dict(current_solving_probability=selected(outputs['logits'][success_index]),target_solving_probability=selected(meta['pi'][success_index]),
                    after_full_update_solving_probability=selected(newout['logits'][success_index]),
                    policy_gradient_norm=optax.global_norm(pg),full_gradient_norm=optax.global_norm(fg),
                    policy_full_gradient_cosine=dot(pg,fg)/(optax.global_norm(pg)*optax.global_norm(fg)+1e-8),
                    solving_logp_derivative_policy_sgd=-dot(sg,pg),solving_logp_derivative_full_sgd=-dot(sg,fg),
                    solving_logp_derivative_actual_update=dot(sg,updates),finite=finite((meta,pg,fg,sg)))
            fn=jax.jit(compute)
            variants={str(scale):{k:float(v) for k,v in fn(learner,batch,jnp.array(scale)).items()} for scale in [0.,.1,1.]}
            reports.append(dict(task=task,checkpoint=str(path) if path else 'initial',reward_multiplier=variants,
                transitions=28,batch=64,successful_action_index=success_index,
                probe_scope='Replicated success-conditioned diagnostic trajectory; oracle prefix then sampled actions; discarded learner copies only'))
            print('PROBE',task,str(path),variants,flush=True)
    save('results/diagnostics/counterfactual_probes.json',reports)
if __name__=='__main__':probe()
