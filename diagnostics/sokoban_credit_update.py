"""One official update on discarded copies; inspect complete successful paths.

The original actor batches, checkpoints, rewards and native Disco103 update are
used unchanged. No resulting parameters/meta-state are saved or continued.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs
from disco_rl import agent as official, types
from disco_experiments.agents import load_disco103,weight_sha256
from diagnostics.sokoban_credit_trace import episode_states,observations


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load_batch(path):
    with np.load(path,allow_pickle=False) as d:
        shape=tuple(map(int,d['observation_shape']))
        bits=np.unpackbits(d['observation_bits'],axis=-1,count=int(np.prod(shape)))
        obs=bits.reshape(bits.shape[:2]+shape).astype(np.float32);logits=d['logits'].copy()
        return types.ActorRollout(observations={'observation':obs},actions=d['actions'].copy(),
            rewards=d['rewards'].copy(),discounts=d['discounts'].copy(),
            agent_outs={'logits':logits},states={},logits=logits)


def find_batch(batch,data):
    found=[]
    for t in range(0,140,28):
        for b in range(0,512,64):
            if np.array_equal(batch.actions[:-1],data['actions'][t:t+28,b:b+64]):
                # Stored actor one_step and learner unroll use different GPU
                # compilation shapes; earlier probes measured errors ~3.5e-5.
                np.testing.assert_allclose(batch.logits[:-1],data['pi_logits'][t:t+28,b:b+64],atol=1e-4,rtol=2e-5)
                np.testing.assert_array_equal(batch.rewards[1:],data['rewards'][t:t+28,b:b+64])
                found.append((t,b))
    assert len(found)==1,found
    return found[0]


def run(source='results/recovery/sokoban_native50k_source',q_root='results/q_audit',
        out='results/sokoban_credit/updates'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    agent=official.Agent(single_observation_spec={'observation':specs.Array((10,10,16),np.float32)},
        single_action_spec=specs.BoundedArray((),np.int32,0,3),
        agent_settings=official.get_settings_disco(),batch_axis_name=None)
    eta=load_disco103();weight_before=weight_sha256()
    @jax.jit
    def update(learner,batch):
        return agent.learner_step(rng=jax.random.PRNGKey(68091),rollout=batch,
            learner_state=learner,agent_net_state={},update_rule_params=eta,is_meta_training=False)
    @jax.jit
    def log_policy(params,obs):
        outputs,_=agent._network.one_step(params,{}, {'observation':obs},jnp.zeros(obs.shape[0],bool))
        return jax.nn.log_softmax(outputs['logits'])
    @jax.jit
    def native_outputs(params,batch):return agent.unroll_net(params,{},batch)[0]['logits']
    reports=[]
    for seed in range(3):
        checkpoint=Path(source)/f'fixed_two__fresh0__seed{seed}'/'policy.pkl'
        before_hash=digest(checkpoint)
        with checkpoint.open('rb') as f:learner=jax.device_put(pickle.load(f))
        case=f'fixed_original50k__seed{seed}';folder=Path(q_root)/case
        with np.load(folder/'trajectories.npz',allow_pickle=False) as a:data={k:a[k] for k in a.files}
        seen=set()
        for path in [folder/'sample_batch.npz',folder/'sample_success_batch.npz']:
            if not path.exists() or digest(path) in seen:continue
            seen.add(digest(path));batch=load_batch(path);time,start=find_batch(batch,data)
            logits=np.asarray(native_outputs(learner.params,batch))
            max_logit_error=float(np.max(np.abs(logits-batch.logits)))
            assert max_logit_error<3e-4,max_logit_error
            # Validate reconstructed observations against the real recorded
            # native frames for all origins in each stream's first episode.
            for b in range(start,start+64):
                length=int(data['first_episode_valid'][:,b].sum())
                states,_,_,_=episode_states(data['actions'][:length,b]);obs=observations(states)
                stop=min(time+28,length)
                if stop>time:
                    np.testing.assert_array_equal(obs[time:stop],batch.observations['observation'][:stop-time,b-start])
            new,_,logs=update(learner,jax.device_put(batch))
            jax.block_until_ready(new.params)
            assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(new))
            episodes=[]
            for b in range(start,start+64):
                length=int(data['first_episode_valid'][:,b].sum())
                if not data['first_episode_success'][b] or not time<=length-1<time+28:continue
                actions=data['actions'][:length,b];states,roles,retained,solved=episode_states(actions)
                assert solved
                obs=observations(states)[:-1]
                old_log=np.asarray(log_policy(learner.params,obs));new_log=np.asarray(log_policy(new.params,obs))
                idx=np.arange(length);delta=new_log[idx,actions]-old_log[idx,actions]
                target_delta=np.log(np.maximum(data['pi_hat'][idx,b,actions],1e-30))-np.log(np.maximum(data['pi'][idx,b,actions],1e-30))
                np.testing.assert_allclose(np.exp(old_log),data['pi'][:length,b],atol=3e-5,rtol=3e-5)
                retained_setup=retained[retained<length-1]
                episodes.append(dict(episode=b,length=length,actions=actions.tolist(),roles=roles,
                    retained_after_loop_erasure=retained.tolist(),steps_in_update_window=int(np.sum((idx>=time)&(idx<time+28))),
                    whole_path_actual_logp_delta=float(delta.sum()),setup_actual_logp_delta_mean=float(delta[:-1].mean()),
                    final_push_actual_logp_delta=float(delta[-1]),
                    retained_setup_actual_logp_delta_mean=float(delta[retained_setup].mean()),
                    retained_path_actual_logp_delta_sum=float(delta[retained].sum()),
                    per_step_actual_logp_delta=delta.tolist(),per_step_target_logp_lift=target_delta.tolist(),
                    before_taken_probability=np.exp(old_log[idx,actions]).tolist(),
                    after_taken_probability=np.exp(new_log[idx,actions]).tolist()))
            canonical=np.asarray([1,3,2,2,1],np.int32)
            states,_,_,solved=episode_states(canonical);assert solved
            obs=observations(states)[:-1];idx=np.arange(len(canonical))
            old=float(np.asarray(log_policy(learner.params,obs))[idx,canonical].sum())
            changed=float(np.asarray(log_policy(new.params,obs))[idx,canonical].sum())
            report=dict(case=case,seed=seed,batch=str(path),original_policy_sha256=before_hash,
                batch_source_window_start=time,batch_source_stream_start=start,
                behaviour_logit_max_error=max_logit_error,original_observation_reconstruction_exact=True,
                successful_first_episodes_with_reward_in_batch=len(episodes),episodes=episodes,
                rewarded_transition_count=int(np.sum((batch.rewards[1:]>0)&(batch.discounts[:-1]>0))),
                canonical_exact_five_action_sequence=dict(actions=canonical.tolist(),before_probability=float(np.exp(old)),
                    after_probability=float(np.exp(changed)),logp_delta=changed-old,
                    scope='Evaluated diagnostic solution only; never supplied as training data'),
                parameter_update_norm=float(logs['global_update_norm']),gradient_norm=float(logs['global_gradient_norm']),
                persisted_training_updates=0,disposable_official_updates=1,
                interpretation='One original reward-containing batch applied to a discarded learner copy. Complete-path probability direction is measured on actual saved observations; no change in evaluation success is claimed.')
            reports.append(report)
            (out/f'seed{seed}__{path.stem}.json').write_text(json.dumps(report,indent=2)+'\n')
            print('CREDIT_UPDATE',seed,path.name,'complete_successes',len(episodes),
                'canonical_delta',changed-old,'setup_deltas',[e['retained_setup_actual_logp_delta_mean'] for e in episodes],flush=True)
        assert digest(checkpoint)==before_hash
        assert weight_sha256()==weight_before
    (out/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='results/recovery/sokoban_native50k_source')
    p.add_argument('--q-root',default='results/q_audit');p.add_argument('--out',default='results/sokoban_credit/updates')
    a=p.parse_args();run(a.source,a.q_root,a.out)
