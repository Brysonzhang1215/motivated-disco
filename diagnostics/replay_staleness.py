"""Change replay composition only, with matched collection/update cadence."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import agent as official
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.release_train import atomic_pickle
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import save, kl, evaluator, host
from diagnostics.disco import collector, instrument
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.replay_sampling import TaggedReplay, choose_batch, merge_rollouts


def update_diagnostics(agent):
    """Observations only: the returned values never enter the optimizer."""
    def measure(before, after, batch, current, forced_fresh):
        a,_=agent.unroll_net(before,{},batch);b,_=agent.unroll_net(after,{},batch)
        c,_=agent.unroll_net(before,{},current)
        valid=batch.discounts[:-1].astype(jnp.float32)
        success=(batch.rewards[1:]>0)&(batch.discounts[1:]==0)&(valid>0)
        selected=lambda x:jnp.take_along_axis(x,batch.actions[:-1,...,None],-1)[...,0]
        delta=selected(jax.nn.softmax(b['logits'][:-1]))-selected(jax.nn.softmax(a['logits'][:-1]))
        logdelta=selected(jax.nn.log_softmax(b['logits'][:-1]))-selected(jax.nn.log_softmax(a['logits'][:-1]))
        avg=lambda x,m:(x*m).sum()/jnp.maximum(m.sum(),1.)
        # Label within-window actions from the same episode as a later solve.
        def backwards(carry,x):
            terminal,solved,mask=x
            carry=jnp.where(terminal,solved,carry)
            return carry,carry&mask
        _,episode_success=jax.lax.scan(backwards,jnp.zeros(success.shape[1],bool),
            (batch.discounts[1:]==0,success,valid>0),reverse=True)
        old_mask=valid*(~forced_fresh[None]);fresh_mask=valid*forced_fresh[None]
        divergence=kl(batch.agent_outs['logits'][:-1],a['logits'][:-1])
        return dict(success_probability_delta=avg(delta,success),
            positive_success_update_fraction=avg(delta>0,success),
            success_episode_action_count=episode_success.sum(),
            success_episode_probability_delta=avg(delta,episode_success),
            success_episode_logp_delta=avg(logdelta,episode_success),
            replay_behaviour_kl=avg(divergence,old_mask),forced_fresh_behaviour_kl=avg(divergence,fresh_mask),
            fresh_behaviour_kl=jnp.mean(kl(current.agent_outs['logits'],c['logits'])),
            fresh_logit_max_error=jnp.max(jnp.abs(current.agent_outs['logits']-c['logits'])),
            replay_policy_kl=avg(kl(a['logits'][:-1],b['logits'][:-1]),old_mask),
            forced_fresh_policy_kl=avg(kl(a['logits'][:-1],b['logits'][:-1]),fresh_mask))
    return jax.jit(measure)


def aggregate(records):
    if not records:return {}
    out={k:float(np.mean([m[k] for m in records])) for k in records[0]}
    count_fields=['success_terminal_count','successful_trajectory_count','success_episode_action_count']
    for k in count_fields:out[k]=sum(m[k] for m in records)
    for k in ['success_logp_delta','success_target_logp_delta','success_probability_delta','positive_success_update_fraction']:
        w=sum(m['success_terminal_count'] for m in records)
        out[k]=sum(m[k]*m['success_terminal_count'] for m in records)/max(w,1)
    for k in ['success_episode_probability_delta','success_episode_logp_delta']:
        w=sum(m['success_episode_action_count'] for m in records)
        out[k]=sum(m[k]*m['success_episode_action_count'] for m in records)/max(w,1)
    for k in ['global_gradient_norm','global_update_norm','fresh_logit_max_error','fresh_behaviour_kl','max_replay_age_updates']:
        out['maximum_'+k]=max(m[k] for m in records)
    return out


def run_task(task, seeds=(0,1,2), fresh_counts=(0,2,8), physical_steps=50000,
             out='results/replay_staleness', resume_root=None, collections_per_update=4):
    train,valid,n=boards_for(task)
    env=DiagnosticEnv(train,2,num_boxes=n,reward_mode='sparse',reset_mode='explicit')
    agent=build_agent(env,{'learning_rate':.0003})
    assert agent.settings.to_dict()==official.get_settings_disco().to_dict()
    eta=load_disco103();assert weight_sha256()=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    collect=collector(env,agent,28);learn=instrument(agent,eta);measure=update_diagnostics(agent)
    init=jax.jit(agent.initial_learner_state);reset=jax.jit(env.reset)
    policy=lambda p,o:agent._network.one_step(p,{},o,jnp.zeros(o['observation'].shape[0],bool))[0]['logits']
    repeats=128 if task=='fixed_two' else 1
    val=evaluator(valid,n,policy,repeats=repeats);tev=evaluator(train,n,policy,repeats=repeats)
    for seed in seeds:
        for nfresh in fresh_counts:
            path=Path(out)/f'{task}__fresh{nfresh}__seed{seed}';path.mkdir(parents=True,exist_ok=True)
            if (path/'result.json').exists():
                recorded=json.loads((path/'result.json').read_text())
                assert recorded['config']['physical_steps']==physical_steps and recorded['completed']
                continue
            config=dict(task=task,seed=seed,fresh_trajectories=nfresh,physical_steps=physical_steps,
                actor_streams=2,collections_per_update=collections_per_update,transitions=28,replay_batch=64,replay_capacity=1024,
                learning_rate=.0003,encoder='original_mlp512x512',reward='sparse',reset='explicit',frame_stack=4,
                weights_sha256=weight_sha256(),initialization='same seed split and initial actor/environment as prior diagnostics',
                upstream_commit='9059a29f7121d60948f25ef165e08e050e9399c8',
                baseline_sampling='original insert-then-uniform-sample with replacement',
                mixed_sampling='old sample before any current insertion; distinct fresh uniformly selected without replacement',
                common_update_checkpoints=[40,100,200])
            save(path/'config.json',config)
            key,lk,ak,ek=jax.random.split(jax.random.PRNGKey(seed),4)
            learner=init(lk);initial=learner.params;actor=agent.initial_actor_state(ak);s,ts=reset(ek)
            replay=TaggedReplay(1024,17000+seed);fresh_rng=np.random.default_rng(29000+seed)
            rows=[];records=[];updates=interaction_slots=collected=0;end_physical=[];previous=np.zeros(4);dead=boxes=0
            version_rows=[];prior_seconds=0.;start=time.monotonic()
            evalkey=jax.random.PRNGKey(88000+seed)
            if resume_root is not None:
                source=Path(resume_root)/path.name
                with (source/'checkpoint.pkl').open('rb') as f:payload=pickle.load(f)
                old_config=payload['config']
                assert physical_steps>old_config['physical_steps']
                excluded={'physical_steps','resumed_from'}
                assert {k:v for k,v in config.items() if k not in excluded}=={k:v for k,v in old_config.items() if k not in excluded}
                learner,actor,s,ts,key=jax.device_put(payload['state']);initial=payload['initial']
                replay=payload['replay'];fresh_rng.bit_generator.state=payload['fresh_rng']
                rows=payload['history']
                for row in rows:
                    if row['checkpoint']=='final':row['checkpoint']=f"budget{old_config['physical_steps']}"
                version_rows=payload['version_rows'];end_physical=payload['end_physical']
                updates,interaction_slots,collected=payload['counters'];previous=np.asarray(payload['previous'])
                prior_seconds=payload['seconds'];config['resumed_from']=str(source)
                save(path/'config.json',config)
            def evaluate(label):
                nonlocal previous,dead,boxes,records
                counters=np.array([s.episodes.sum(),s.solves.sum(),s.return_sum.sum(),s.steps.sum()],float)
                interval=counters-previous;previous=counters
                row=dict(checkpoint=label,steps=int(counters[3]),interaction_slots=interaction_slots,updates=updates,
                    seconds=prior_seconds+time.monotonic()-start,
                    train=host(tev(learner.params,jax.random.fold_in(evalkey,2))),evaluation=host(val(learner.params,evalkey)),
                    greedy=host(val(learner.params,evalkey,True)),episodes=int(interval[0]),successful_episodes=int(interval[1]),
                    online_success=float(interval[1]/max(interval[0],1)),external_return=float(interval[2]/max(interval[0],1)),
                    terminal_boxes=boxes/max(interval[0],1),deadlock_frequency=dead/max(interval[0],1),metrics=aggregate(records))
                rows.append(row);records=[];dead=boxes=0
                save(path/'progress.json',dict(config=config,history=rows))
                print(path.name,label,'steps',row['steps'],'updates',updates,'eval',row['evaluation']['success_rate'],
                    'train',row['train']['success_rate'],'fresh_error',row['metrics'].get('maximum_fresh_logit_max_error'),flush=True)
            if resume_root is None:evaluate('initial')
            next_physical_eval=(int(s.steps.sum())//50000+1)*50000
            while int(s.steps.sum())<physical_steps:
                chunks=[];versions=[]
                # No optimization here: all four windows use EXACTLY learner.params.
                for _ in range(collections_per_update):
                    key,ck,uk=jax.random.split(key,3)
                    actor,s,ts,rollout,dl,bx=collect(learner.params,actor,s,ts,ck)
                    chunks.append(rollout);versions.extend([updates]*2)
                    dead+=int(dl);boxes+=int(bx);interaction_slots+=56
                    end_physical.extend([int(s.steps.sum())]*2)
                current=merge_rollouts(chunks);count=current.rewards.shape[1]
                ids=np.arange(collected,collected+count,dtype=np.int64);collected+=count
                assert len(set(versions))==1 and versions[0]==updates
                batch,meta=choose_batch(replay,current,updates,ids,nfresh,fresh_rng)
                if batch is None:continue
                forced=meta['forced_fresh'];assert int(forced.sum())==nfresh
                assert len(np.unique(meta['trajectory_ids'][forced]))==nfresh
                assert np.all(meta['policy_versions'][forced]==updates)
                age=updates-meta['policy_versions'];assert np.all(age>=0)
                old_age=age[~forced];sample_ids=meta['trajectory_ids']
                physical_age=int(s.steps.sum())-np.asarray(end_physical)[sample_ids]
                slot_age=interaction_slots-(sample_ids//2+1)*56
                assert np.all(physical_age>=0) and np.all(slot_age>=0)
                before=learner.params
                learner,m=learn(learner,batch,actor,uk)
                extra=measure(before,learner.params,batch,current,jnp.asarray(forced))
                values=host(m)|host(extra)
                assert values['finite']==1 and all(np.isfinite(v) for v in values.values())
                assert values['actual_parameter_delta_norm']>0
                assert values['fresh_behaviour_kl']<1e-6 and values['fresh_logit_max_error']<1e-3
                values.update(mean_replay_age_updates=float(old_age.mean()),p95_replay_age_updates=float(np.quantile(old_age,.95)),
                    max_replay_age_updates=float(old_age.max()),mean_batch_age_updates=float(age.mean()),
                    mean_replay_age_physical_steps=float(physical_age[~forced].mean()),
                    mean_replay_age_interaction_slots=float(slot_age[~forced].mean()),
                    forced_fresh_count=float(nfresh),current_group_count=float(meta['is_current_group'].sum()))
                records.append(values)
                # Per-update scalar evidence (versions/ages never go into the learner).
                version_rows.append(dict(update=updates,steps=int(s.steps.sum()),interaction_slots=interaction_slots,
                    fresh_unique_count=int(np.unique(sample_ids[forced]).size),fresh_policy_age_max=int(age[forced].max()) if nfresh else None,
                    **values))
                updates+=1
                if updates in (40,100,200) or (resume_root is not None and updates in (400,600,800)):evaluate(f'update{updates}')
                elif resume_root is not None and int(s.steps.sum())>=next_physical_eval and int(s.steps.sum())<physical_steps:
                    evaluate(f'physical{next_physical_eval}');next_physical_eval+=50000
            evaluate('final')
            elapsed=prior_seconds+time.monotonic()-start
            atomic_pickle(path/'checkpoint.pkl',dict(config=config,state=jax.device_get((learner,actor,s,ts,key)),initial=jax.device_get(initial),
                replay=replay,fresh_rng=fresh_rng.bit_generator.state,history=rows,version_rows=version_rows,end_physical=end_physical,
                counters=(updates,interaction_slots,collected),previous=previous,seconds=elapsed))
            atomic_pickle(path/'policy.pkl',jax.device_get(learner))
            save(path/'updates.json',version_rows)
            change=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,learner.params,initial)))
            save(path/'result.json',dict(config=config,history=rows,completed=True,parameter_change_norm=change))
            assert weight_sha256()==config['weights_sha256']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['fixed_two','randomized_two'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--fresh',nargs='+',type=int,default=[0,2,8])
    p.add_argument('--steps',type=int,default=50000);p.add_argument('--out',default='results/replay_staleness');p.add_argument('--resume-root');p.add_argument('--collections',type=int,choices=[1,4],default=4)
    a=p.parse_args();run_task(a.task,a.seeds,a.fresh,a.steps,a.out,a.resume_root,a.collections)
