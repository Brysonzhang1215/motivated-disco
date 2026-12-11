"""One-shot source/weights audit and diagnostic-only successful-trajectory probes."""
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import types,agent as official
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.sokoban_train import build_agent
from diagnostics.env import DiagnosticEnv,fixed_board
from diagnostics.disco import instrument
from diagnostics.common import save,host,kl,finite

def oracle_rollout(agent,learner,env,actions):
    s,ts=env.reset(jax.random.PRNGKey(123));actor={};ats=[]
    for a in actions:
        out,actor=agent.actor_step(learner.params,jax.random.PRNGKey(17),ts,actor)
        out=out.replace(actions=jnp.array([a],jnp.int32));ats.append(out)
        s,ts=env.step(s,out.actions)
    out,_=agent.actor_step(learner.params,jax.random.PRNGKey(17),ts,actor);ats.append(out)
    return types.ActorRollout.from_timestep(jax.tree.map(lambda *x:jnp.stack(x),*ats))

def audit(out):
    upstream=Path('/workspace/disco-sokoban/vendor/disco_rl');installed=Path(importlib.import_module('disco_rl').__file__).parent
    verified=[]
    for source in (upstream/'disco_rl').rglob('*.py'):
        rel=source.relative_to(upstream)
        original=subprocess.check_output(['git','-C',str(upstream),'show',f'HEAD:{rel}'])
        assert original==source.read_bytes()==(installed/source.relative_to(upstream/'disco_rl')).read_bytes()
        verified.append(str(rel))
    weights=upstream/'disco_rl/update_rules/weights/disco_103.npz'
    assert weights.read_bytes()==subprocess.check_output(['git','-C',str(upstream),'show','HEAD:disco_rl/update_rules/weights/disco_103.npz'])
    eta=load_disco103();eta_hash=weight_sha256()
    assert eta_hash=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    env=DiagnosticEnv(fixed_board(2),1);agent=build_agent(env,{'learning_rate':.0003})
    assert agent.settings.to_dict()==official.get_settings_disco().to_dict()
    spec,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(spec)==jax.tree.structure(eta)
    assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip(jax.tree.leaves(spec),jax.tree.leaves(eta)))
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    # Valid sequence: push first box right, go left/down/down and push second right.
    batch=oracle_rollout(agent,learner,env,[1,3,2,2,1])
    assert float(batch.rewards[-1,0])==10 and not bool(batch.discounts[-1,0])
    step=instrument(agent,eta);probes=[]
    for i in range(5):
        new,m=step(learner,batch,{},jax.random.PRNGKey(i));probes.append(host(m));learner=new
    # Counterfactual zero reward from the SAME initial params and meta-memory.
    initial=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    _,zero=step(initial,batch.replace(rewards=jnp.zeros_like(batch.rewards)),{},jax.random.PRNGKey(0))
    # Decompose first-step gradients with fixed original targets, without applying them.
    outputs,_=agent.unroll_net(initial.params,{},batch)
    inputs=types.UpdateRuleInputs(observations=batch.observations,actions=batch.actions,rewards=batch.rewards[1:],
        is_terminal=batch.discounts[1:]==0,behaviour_agent_out=batch.agent_outs,agent_out=outputs,value_out=None)
    meta,_=agent.update_rule.unroll_meta_net(eta,initial.params,{},initial.meta_state,inputs,
        agent.settings.hyper_params.to_dict(),agent._network.unroll,jax.random.PRNGKey(0))
    def loss(p,policy_only):
        outs,_=agent.unroll_net(p,{},batch)
        if policy_only:return kl(jax.lax.stop_gradient(meta['pi']),outs['logits'][:-1]).mean()
        return agent._loss(p,{},initial.meta_state,batch,meta,False)[0]
    grads=jax.jit(jax.grad(loss),static_argnums=1)(initial.params,False)
    pgrads=jax.jit(jax.grad(loss),static_argnums=1)(initial.params,True)
    group={k:float(optax.global_norm(v)) for k,v in grads.items()}
    report=dict(backend=jax.default_backend(),devices=[str(d) for d in jax.devices()],verified_files=verified,
        upstream_commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip(),
        weights_sha256=eta_hash,weight_tensor_count=len(jax.tree.leaves(eta)),weights_finite=bool(finite(eta)),
        rule_shape_dtype_match=True,official_settings_match=True,agent_state_empty=(not bool(jax.tree.leaves(batch.states))),
        head_shapes={k:list(v.shape[2:]) for k,v in batch.agent_outs.items()},
        successful_trajectory_probes=probes,zero_reward_probe=host(zero),
        gradient_norms_by_module=group,policy_only_gradient_norm=float(optax.global_norm(pgrads)),
        gradients_finite=bool(finite(grads)),policy_gradients_finite=bool(finite(pgrads)),
        oracle_used_only_in_discarded_diagnostic_copies=True)
    assert weight_sha256()==eta_hash
    save(Path(out)/'audit.json',report)
    print('AUDIT_OK',report['backend'],len(verified),'files',flush=True)

if __name__=='__main__':audit('results/diagnostics')
