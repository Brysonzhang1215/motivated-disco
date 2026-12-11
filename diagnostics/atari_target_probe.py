"""Frozen native-shape Disco103 Atari target and gradient diagnostics.

Never collect training data, apply optimizer steps, or persist updated state.
The original official rule computes targets; its returned meta-state is ignored.
Positive external reward identifies an observed transition, not causal action
credit: Space Invaders shots can pay off several decisions after they are fired.
"""
import argparse
import functools
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types
from disco_rl.value_fns import value_utils
from disco_experiments.agents import load_disco103, weight_sha256
from diagnostics.atari_env import AtariBatch
from diagnostics.atari_train import build, save
from diagnostics.atari_frozen_probe import load_probe_batch, ACTION_NAMES

FIRE=(1,4,5)
MOVEMENT=(2,3,4,5)
COMPONENTS=('pi','y','z','q','aux')
decode=jax.vmap(functools.partial(value_utils.get_values_from_net_outs,
    categorical_value=True,max_abs_value=300.,nonlinear_transform=True),in_axes=2,out_axes=2)


def hash_file(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def native_probe(agent,eta):
    def probe(learner,batch):
        outputs,_=agent.unroll_net(learner.params,{},batch)
        inputs=types.UpdateRuleInputs(observations=batch.observations,actions=batch.actions,
            rewards=batch.rewards[1:],is_terminal=batch.discounts[1:]==0,
            behaviour_agent_out=batch.agent_outs,agent_out=outputs,value_out=None)
        meta,_=agent.update_rule.unroll_meta_net(meta_params=eta,params=learner.params,
            state={},meta_state=learner.meta_state,rollout=inputs,
            hyper_params=agent.settings.hyper_params.to_dict(),
            unroll_policy_fn=agent._network.unroll,rng=jax.random.PRNGKey(91517),axis_name=None)
        # These exact outputs support both scalar reporting and the original
        # fixed-target loss; no surrogate or corrected targets are substituted.
        keep=('pi','y','z','q_td','q_target','q_value','normalized_q_td',
              'adv','normalized_adv','qv_adv','normalized_qv_adv')
        selected_meta={name:meta[name] for name in keep}
        pi=jax.nn.softmax(outputs['logits'][:-1]);hat=jax.nn.softmax(meta['pi'])
        q=decode(outputs['q'])[:-1];target_q=decode(meta['target_out']['q'])[:-1]
        select=lambda x:jnp.take_along_axis(x,batch.actions[:-1,...,None],-1)[...,0]
        entropy=lambda p:-(p*jnp.log(jnp.maximum(p,1e-30))).sum(-1)
        data=dict(pi=pi,pi_hat=hat,q_raw=q,target_q_raw=target_q,
            q_target=meta['q_target'],q_td=meta['q_td'],adv=meta['adv'],
            normalized_adv=meta['normalized_adv'],qv_adv=meta['qv_adv'][:-1],
            normalized_qv_adv=meta['normalized_qv_adv'][:-1],
            selected_q=select(q),selected_target_q=select(target_q),
            selected_probability=select(pi),selected_target_probability=select(hat),
            selected_target_logp_lift=jnp.log(jnp.maximum(select(hat),1e-30))-jnp.log(jnp.maximum(select(pi),1e-30)),
            policy_entropy=entropy(pi),target_policy_entropy=entropy(hat),
            target_to_policy_kl=(hat*(jnp.log(jnp.maximum(hat,1e-30))-jnp.log(jnp.maximum(pi,1e-30)))).sum(-1),
            fire_mass=pi[...,jnp.array(FIRE)].sum(-1),target_fire_mass=hat[...,jnp.array(FIRE)].sum(-1),
            movement_mass=pi[...,jnp.array(MOVEMENT)].sum(-1),target_movement_mass=hat[...,jnp.array(MOVEMENT)].sum(-1),
            left_only_mass=pi[...,3],target_left_only_mass=hat[...,3],
            left_mass=pi[...,3]+pi[...,5],target_left_mass=hat[...,3]+hat[...,5],
            actions=batch.actions[:-1],rewards=batch.rewards[1:],
            done=batch.discounts[1:]==0,valid=batch.discounts[:-1]>0,
            behaviour_logit_max_error=jnp.max(jnp.abs(outputs['logits']-batch.agent_outs['logits'])))
        return selected_meta,data
    return jax.jit(probe)


def stats(values):
    values=np.asarray(values,np.float64)
    if not values.size:return None
    assert np.isfinite(values).all()
    return dict(n=int(values.size),mean=float(values.mean()),sd=float(values.std()),
                min=float(values.min()),max=float(values.max()))


def summarize(data):
    valid=np.asarray(data['valid'],bool)
    positive=np.asarray(data['rewards'])>0
    groups=dict(all_valid=valid,positive_reward=valid&positive,zero_reward=valid&~positive,
                terminal=valid&np.asarray(data['done'],bool))
    result={}
    fields=('fire_mass','target_fire_mass','movement_mass','target_movement_mass',
        'left_only_mass','target_left_only_mass','left_mass','target_left_mass',
        'policy_entropy','target_policy_entropy','target_to_policy_kl',
        'selected_probability','selected_target_probability','selected_target_logp_lift',
        'selected_q','selected_target_q','q_target','q_td','adv','normalized_adv')
    for name,mask in groups.items():
        group=dict(transitions=int(mask.sum()))
        group.update({field:stats(data[field][mask]) for field in fields})
        for field in ('fire_mass','movement_mass','left_only_mass','left_mass'):
            group[field+'_target_minus_policy']=stats((data['target_'+field]-data[field])[mask])
        if mask.any():
            group.update(policy_by_action=np.mean(data['pi'][mask],axis=0).tolist(),
                target_policy_by_action=np.mean(data['pi_hat'][mask],axis=0).tolist(),
                q_by_action=np.mean(data['q_raw'][mask],axis=0).tolist(),
                target_network_q_by_action=np.mean(data['target_q_raw'][mask],axis=0).tolist(),
                fraction_target_increases_taken_probability=float(np.mean(data['selected_target_probability'][mask]>data['selected_probability'][mask])),
                fraction_negative_advantage=float(np.mean(data['adv'][mask]<0)))
        result[name]=group
    actions=np.asarray(data['actions']);action_groups=[]
    for action,name in enumerate(ACTION_NAMES):
        take=valid&(actions==action)
        action_groups.append(dict(action=action,name=name,transitions=int(take.sum()),
            advantage=stats(data['adv'][take]),selected_target_logp_lift=stats(data['selected_target_logp_lift'][take]),
            fire_mass_target_delta=stats((data['target_fire_mass']-data['fire_mass'])[take])))
    result['taken_action_cohorts']=action_groups
    result['behaviour_logit_max_error']=float(data['behaviour_logit_max_error'])
    result['reward_cohort_caveat']='Reward>0 is an observed delayed payoff, not proof that the contemporaneous chosen action caused it.'
    return result


def attribution_functions(agent):
    hp=agent.settings.hyper_params.to_dict()
    mask_average=lambda x,b:(x*(b.discounts[:-1]>0)).sum()/jnp.maximum((b.discounts[:-1]>0).sum(),1)
    def losses(params,batch,meta):
        outputs,_=agent.unroll_net(params,{},batch)
        inputs=types.UpdateRuleInputs(observations=batch.observations,actions=batch.actions,
            rewards=batch.rewards[1:],is_terminal=batch.discounts[1:]==0,
            behaviour_agent_out=batch.agent_outs,agent_out=outputs,value_out=None)
        values=[]
        for component in COMPONENTS:
            costs={**hp,'pi_cost':0.,'y_cost':0.,'z_cost':0.,'value_cost':0.,'aux_policy_cost':0.}
            cost_name={'pi':'pi_cost','y':'y_cost','z':'z_cost','q':'value_cost','aux':'aux_policy_cost'}[component]
            costs[cost_name]=hp[cost_name]
            if component=='q':per_step,_=agent.update_rule.agent_loss_no_meta(inputs,meta,costs)
            else:per_step,_=agent.update_rule.agent_loss(inputs,meta,costs,backprop=False)
            values.append(mask_average(per_step,batch))
        return jnp.stack(values)
    def original(params,batch,meta,meta_state):
        return agent._loss(params,{},meta_state,batch,meta,is_meta_training=False)[0]
    # Only derivatives are evaluated. No optimizer.update or apply_updates call.
    return (jax.jit(losses),jax.jit(jax.jacrev(losses)),
            jax.jit(jax.value_and_grad(original)))


def cosine(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64)
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denominator) if denominator>1e-30 else None


def gradient_attribution(learner,batch,meta,functions):
    losses,jacobian,original=functions
    component_losses=np.asarray(losses(learner.params,batch,meta),np.float64)
    component_grads=jax.device_get(jacobian(learner.params,batch,meta))
    official_value,official_grad=original(learner.params,batch,meta,learner.meta_state)
    official_value=float(official_value);official_grad=jax.device_get(official_grad)
    summed=jax.tree.map(lambda x:np.asarray(x).sum(axis=0),component_grads)
    leaves=list(zip(jax.tree.leaves(summed),jax.tree.leaves(official_grad)))
    max_error=max(float(np.max(np.abs(a-b))) for a,b in leaves)
    summed_flat=np.concatenate([x.reshape(-1) for x in jax.tree.leaves(summed)])
    original_flat=np.concatenate([x.reshape(-1) for x in jax.tree.leaves(official_grad)])
    relative=float(np.linalg.norm(summed_flat-original_flat)/max(np.linalg.norm(original_flat),1e-30))
    np.testing.assert_allclose(component_losses.sum(),official_value,atol=2e-5,rtol=2e-5)
    assert relative<2e-4,(relative,max_error)
    groups=dict(all_parameters=list(component_grads),
        shared_encoder=[name for name in component_grads if '/torso/' in name],
        policy_head=[name for name in component_grads if '/torso_head/' in name])
    # The released net numbers its heads instead of retaining output names in
    # Haiku paths. The first head is logits; exact '/torso_head/' excludes the
    # other numbered heads (torso_head_1 etc). Verify its actual action shape.
    assert len(groups['policy_head'])==1,groups['policy_head']
    for module in groups['policy_head']:
        assert np.asarray(learner.params[module]['b']).shape==(6,)
        assert np.asarray(learner.params[module]['w']).shape==(512,6)
    report={}
    for name,modules in groups.items():
        if not modules:
            report[name]=dict(modules=[],status='No matching module names; do not infer zero gradient')
            continue
        matrix=np.concatenate([np.asarray(v).reshape((len(COMPONENTS),-1))
            for module in modules for v in jax.tree.leaves(component_grads[module])],axis=1).astype(np.float64)
        total=matrix.sum(0);others=matrix[1:].sum(0)
        report[name]=dict(modules=modules,parameter_coordinates=int(matrix.shape[1]),
            component_gradient_norms={k:float(np.linalg.norm(matrix[i])) for i,k in enumerate(COMPONENTS)},
            total_gradient_norm=float(np.linalg.norm(total)),
            cosine_matrix=[[cosine(a,b) for b in matrix] for a in matrix],
            total_vs_policy_gradient_cosine=cosine(total,matrix[0]),
            other_losses_vs_policy_gradient_cosine=cosine(others,matrix[0]),
            total_dot_policy=float(np.dot(total,matrix[0])))
    return dict(component_order=COMPONENTS,weighted_component_losses=dict(zip(COMPONENTS,component_losses.tolist())),
        official_combined_loss=official_value,loss_sum_matches_official=True,
        component_gradient_sum_matches_official=True,gradient_sum_relative_l2_error=relative,
        gradient_sum_max_absolute_error=max_error,groups=report,
        interpretation='Raw gradient attribution with fixed original targets. Negative cosine indicates local opposition, not proof of a harmful Adam update. Adam transforms, trajectory behavior and causal learning improvement are not measured.',
        optimizer_steps_taken=0)


def run(out='results/atari_investigation',source='results/atari',frozen_root=None,seeds=(0,1,2),gradients=False):
    root=Path(out);frozen=Path(frozen_root) if frozen_root else root/'frozen'
    output=root/'targets';output.mkdir(parents=True,exist_ok=True)
    # Only need the unchanged specs; creating a batch1 emulator advances no game.
    spec_env=AtariBatch(batch_size=1,eval_mode=True)
    try:agent=build(spec_env)
    finally:spec_env.close()
    eta=load_disco103();weight_before=weight_sha256();probe=native_probe(agent,eta)
    attribution=attribution_functions(agent) if gradients else None
    reports=[]
    for seed in seeds:
        checkpoint=Path(source)/f'seed{seed}'/'checkpoint.pkl';before=hash_file(checkpoint)
        with checkpoint.open('rb') as handle:record=pickle.load(handle)
        learner=jax.device_put(record['learner'])
        folder=frozen/f'trained_seed{seed}__rng{seed}'
        paths=[p for p in (folder/'native_batch.npz',folder/'native_reward_batch.npz') if p.exists()]
        if not paths:
            raise FileNotFoundError('No native frozen-policy batch: '+str(folder))
        gradient_path=paths[-1]
        for path in paths:
            batch=jax.device_put(load_probe_batch(path))
            assert batch.actions.shape==(29,64),batch.actions.shape
            meta,data=probe(learner,batch)
            host=jax.device_get(data)
            assert all(np.isfinite(x).all() for x in host.values())
            assert float(host['behaviour_logit_max_error'])<3e-4
            result=dict(seed=seed,batch=str(path),checkpoint_sha256=before,
                weights_sha256=weight_before,action_names=ACTION_NAMES,
                meta_state='Saved checkpoint state held fixed; returned state discarded',
                input_shape=[28,64],optimizer_steps_taken=0,targets=summarize(host))
            if gradients and path==gradient_path:
                result['gradient_attribution']=gradient_attribution(learner,batch,meta,attribution)
            case=output/f'seed{seed}__{path.stem}'
            save(case.with_suffix('.json'),result)
            np.savez_compressed(case.with_suffix('.npz'),**host)
            reports.append(result)
            print('ATARI_TARGET',seed,path.name,'rewarded',result['targets']['positive_reward']['transitions'],
                'fire_delta',result['targets']['all_valid']['fire_mass_target_minus_policy']['mean'],
                'gradient',bool(result.get('gradient_attribution')),flush=True)
        assert hash_file(checkpoint)==before
        assert weight_sha256()==weight_before
    save(output/'summary.json',reports)
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/atari_investigation')
    p.add_argument('--source',default='results/atari');p.add_argument('--frozen-root')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--gradients',action='store_true')
    a=p.parse_args();run(a.out,a.source,a.frozen_root,a.seeds,a.gradients)
