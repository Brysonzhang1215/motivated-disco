"""Instrument the released learner without changing its update rule."""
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
from disco_rl import types
from disco_experiments.sokoban_train import build_agent
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.compact_replay import CompactReplay
from diagnostics.env import DiagnosticEnv,boards_for
from diagnostics.networks import cnn_network
from diagnostics.common import save,entropy,kl,finite,evaluator,host

def collector(env,agent,length=28,*,count_early=False):
    def collect(params,actor,s,ts,key):
        def step(carry,key):
            s,ts,actor=carry
            ats,actor=agent.actor_step(params,key,ts,actor)
            ns,nt=env.step(s,ats.actions)
            terminal=(nt.step_type==2)&(~s.last)
            deadlock=terminal&jax.vmap(env.corner_deadlock)(ns.board)
            if count_early:
                early=terminal & (nt.reward==0) & (ns.board.step_count < env.core.time_limit)
                deadlock=jnp.stack((deadlock,early),axis=-1)
            return (ns,nt,actor),(ats,deadlock,terminal*jax.vmap(env.boxes)(ns.board))
        keys=jax.random.split(key,length+1)
        (s,ts,actor),(ats,dead,boxes)=jax.lax.scan(step,(s,ts,actor),keys[:-1])
        bootstrap,_=agent.actor_step(params,keys[-1],ts,actor)
        ats=jax.tree.map(lambda x,y:jnp.concatenate([x,y[None]],0),ats,bootstrap)
        return actor,s,ts,types.ActorRollout.from_timestep(ats),dead.sum(axis=(0,1)),boxes.sum()
    return jax.jit(collect)

def instrument(agent,eta):
    def update(learner,batch,actor,key):
        new,_,logs=agent.learner_step(rng=key,rollout=batch,learner_state=learner,agent_net_state=actor,
            update_rule_params=eta,is_meta_training=False)
        old,_=agent.unroll_net(learner.params,actor,batch)
        out,_=agent.unroll_net(new.params,actor,batch)
        meta=logs['meta_out'];valid=batch.discounts[:-1].astype(jnp.float32);den=jnp.maximum(valid.sum(),1.)
        success=(batch.rewards[1:]>0)&(batch.discounts[1:]==0)&(valid>0)
        # A trajectory containing a solve may include other episodes; label it accordingly.
        successful_trajectory=jnp.broadcast_to(success.any(0)[None],success.shape)&(valid>0)
        selected=lambda x:jnp.take_along_axis(jax.nn.log_softmax(x),batch.actions[:-1,...,None],axis=-1)[...,0]
        delta=selected(out['logits'][:-1])-selected(old['logits'][:-1])
        target_delta=selected(meta['pi'])-selected(old['logits'][:-1])
        avg=lambda x:(x*valid).sum()/den
        masked=lambda x,m:(x*m).sum()/jnp.maximum(m.sum(),1.)
        z=jnp.take_along_axis(old['z'][:-1],batch.actions[:-1,...,None,None],axis=2)[:,:,0]
        metrics={k:v for k,v in logs.items() if k!='meta_out'}
        metrics.update(y_loss=avg(kl(meta['y'],old['y'][:-1])),z_loss=avg(kl(meta['z'],z)),
            policy_kl=avg(kl(old['logits'][:-1],out['logits'][:-1])),
            behaviour_kl=avg(kl(batch.agent_outs['logits'][:-1],old['logits'][:-1])),
            success_terminal_count=success.sum(),successful_trajectory_count=success.any(0).sum(),
            success_logp_delta=masked(delta,success),successful_trajectory_logp_delta=masked(delta,successful_trajectory),
            success_target_logp_delta=masked(target_delta,success),
            actual_parameter_delta_norm=optax.global_norm(jax.tree.map(lambda a,b:a-b,new.params,learner.params)),
            policy_head_delta_norm=optax.global_norm({k:v for k,v in jax.tree.map(lambda a,b:a-b,new.params,learner.params).items() if '/torso_head/' in k}),
            finite=finite((new,meta)),target_probability_error=jnp.max(jnp.stack([jnp.max(jnp.abs(jax.nn.softmax(meta[k]).sum(-1)-1)) for k in ['pi','y','z']])))
        for k in ['pi','y','z']:
            metrics['target_'+k+'_min']=jnp.min(meta[k]);metrics['target_'+k+'_max']=jnp.max(meta[k])
        return new,metrics
    return jax.jit(update)


def center_training_walls(agent, train_boards, frame_stack=4):
    """Subtract the training-set mean wall plane from each stacked frame."""
    from disco_experiments.input_normalization import condition_network
    walls = (train_boards[0] == 1).mean(axis=0, dtype=np.float32)
    reference = np.zeros((*walls.shape, 4 * frame_stack), dtype=np.float32)
    reference[..., ::4] = walls[..., None]
    agent._network = condition_network(
        agent._network, reference, np.ones(4 * frame_stack, dtype=np.float32))

def run(task,lr,seeds,steps,out,encoder='mlp',reward='sparse',reset='explicit',ppo_features=False,ppo_actor=False,donor_path=None,early_deadlock=False,start_curriculum=False,track_long=False):
    train,valid,n=boards_for(task)
    env=DiagnosticEnv(train,2,num_boxes=n,reward_mode=reward,reset_mode=reset)
    if start_curriculum:
        if (task, reward, reset, early_deadlock) != ('fixed_two', 'sparse', 'explicit', False):
            raise ValueError('Start curriculum is defined on the original fixed two-box task')
        from diagnostics.sokoban_start_curriculum import PHASES, phase_environments
        phased = phase_environments()
        env = phased[0][1]
    if early_deadlock:
        if (task,reward,reset)!=('fixed_two','sparse','explicit'):
            raise ValueError('Early termination requires the fixed two-box sparse task with explicit reset')
        from diagnostics.sokoban_early_terminal import DeadlockTrainingEnv
        env=DeadlockTrainingEnv(train,2)
    agent=build_agent(env,{'learning_rate':lr})
    if encoder=='cnn': agent._network=cnn_network(agent)
    elif encoder=='mlp_center_walls': center_training_walls(agent, train)
    elif encoder!='mlp': raise ValueError(f'Unknown encoder: {encoder}')
    eta=load_disco103();collect=collector(env,agent,count_early=early_deadlock);learn=instrument(agent,eta)
    if start_curriculum:
        phase_collectors = [collect] + [collector(e,agent) for _,e in phased[1:]]
    policy=lambda p,o:agent._network.one_step(p,{},o,jnp.zeros(o['observation'].shape[0],bool))[0]['logits']
    val=evaluator(valid,n,policy,reward_mode=reward,reset_mode=reset,repeats=128 if task.startswith('fixed') else 1)
    tev=evaluator(train,n,policy,reward_mode=reward,reset_mode=reset,repeats=128 if task.startswith('fixed') else 1)
    init=jax.jit(agent.initial_learner_state)
    if donor_path and not (ppo_features or ppo_actor):
        raise ValueError('A donor path requires an explicit transfer mode')
    if ppo_features or ppo_actor:
        from diagnostics.sokoban_feature_transfer import DONOR, transplant
        from diagnostics.sokoban_credit_update import digest
        donor_path = Path(donor_path or DONOR)
        with donor_path.open('rb') as handle:
            donor = pickle.load(handle)
    for seed in seeds:
        name=f'{task}__disco__{encoder}__{lr:g}__seed{seed}__{reward}__{reset}'
        if ppo_features:
            name += '__ppo_features'
        if ppo_actor:
            name += '__ppo_actor'
        if early_deadlock:
            name += '__early_deadlock'
        if start_curriculum:
            name += '__start_curriculum'
        path=Path(out)/name;path.mkdir(parents=True,exist_ok=True)
        if (path/'result.json').exists():
            if start_curriculum and json.loads((path/'result.json').read_text())['config']['steps']!=steps:
                raise ValueError('Use a separate output directory for a different budget')
            if early_deadlock and json.loads((path/'result.json').read_text())['config']['steps']!=steps:
                raise ValueError('Use a separate output directory for a different budget')
            if ppo_features or ppo_actor:
                saved = json.loads((path/'result.json').read_text())['config']
                if saved['donor_sha256'] != digest(donor_path) or saved['steps'] != steps:
                    raise ValueError('Existing transfer run has a different donor or budget')
            continue
        config=dict(task=task,algorithm='disco',encoder=encoder,learning_rate=lr,seed=seed,steps=steps,reward=reward,reset=reset,
            actor_streams=2,transitions=28,replay_batch=64,replay_capacity=1024,frame_stack=4,
            weights_sha256=weight_sha256(),discount=.997,upstream_commit='9059a29f7121d60948f25ef165e08e050e9399c8')
        if ppo_features or ppo_actor:
            config.update(initialization='PPO torso and policy head' if ppo_actor else 'PPO torso only; fresh Disco heads',
                          donor=str(donor_path),donor_sha256=digest(donor_path))
        if early_deadlock:
            config.update(training_terminal='proven_irrecoverable_or_normal',evaluation_terminal='original_120_step')
        if start_curriculum:
            config.update(start_phases=PHASES,evaluation_start='original fixed board',initialization='native random')
        save(path/'config.json',config)
        key,lk,ak,ek=jax.random.split(jax.random.PRNGKey(seed),4)
        learner=init(lk)
        if ppo_features or ppo_actor:
            learner = transplant(learner, donor, include_policy=ppo_actor)
        initial=learner.params;actor=agent.initial_actor_state(ak);s,ts=jax.jit(env.reset)(ek)
        replay=CompactReplay(1024,17000+seed);rows=[];updates=0;metrics_list=[];previous=np.zeros(4);dead=boxes=0
        start=time.monotonic();evalkey=jax.random.PRNGKey(88000+seed)
        early_count=0
        thresholds=[0,10000,25000,50000,steps]
        if start_curriculum or track_long:
            thresholds += list(range(75_000,steps,25_000))
        if start_curriculum:
            phase = 0
            collect = phase_collectors[phase]
        for threshold in sorted(set(t for t in thresholds if t<=steps)):
            while int(s.steps.sum())<threshold:
                if (start_curriculum and phase+1<len(phased) and int(s.steps.sum())>=phased[phase+1][0]
                        and not np.any(np.asarray(s.last))):
                    # Any pending LAST must reset from the board advertised on that LAST.
                    # Current episodes carry over and use the new sampler at their next reset.
                    phase+=1
                    collect=phase_collectors[phase]
                key,ck,uk=jax.random.split(key,3)
                actor,s,ts,rollout,dl,bx=collect(learner.params,actor,s,ts,ck)
                if early_deadlock:
                    corners, early = np.asarray(dl)
                    early_count += int(early)
                    dead += int(corners)
                else:
                    dead += int(dl)
                boxes+=int(bx);replay.add(rollout)
                if replay.size<64:continue
                batch=replay.sample(64)
                learner,m=learn(learner,batch,actor,uk)
                m=host(m)
                if m['finite']!=1 or not all(np.isfinite(v) for v in m.values()):raise FloatingPointError(name)
                if m['actual_parameter_delta_norm']==0:raise AssertionError('No parameter update')
                metrics_list.append(m);updates+=1
                if early_deadlock and updates==870:
                    equal=dict(steps=int(s.steps.sum()),updates=updates,evaluation=host(val(learner.params,evalkey)))
                    save(path/'matched_870_updates.json',equal)
                    with (path/'matched_870_policy.pkl').open('wb') as handle:
                        pickle.dump(jax.device_get(learner),handle)
            counters=np.array([s.episodes.sum(),s.solves.sum(),s.return_sum.sum(),s.steps.sum()],float)
            interval=counters-previous;previous=counters
            agg={k:float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]} if metrics_list else {}
            if metrics_list:
                for field in ['success_terminal_count','successful_trajectory_count']:agg[field]=sum(m[field] for m in metrics_list)
                w=sum(m['success_terminal_count'] for m in metrics_list)
                for field in ['success_logp_delta','success_target_logp_delta']:
                    agg[field]=sum(m[field]*m['success_terminal_count'] for m in metrics_list)/max(w,1)
                agg['minimum_gradient_norm']=min(m['global_gradient_norm'] for m in metrics_list)
                agg['maximum_gradient_norm']=max(m['global_gradient_norm'] for m in metrics_list)
                agg['maximum_update_norm']=max(m['global_update_norm'] for m in metrics_list)
            row=dict(steps=int(counters[3]),updates=updates,seconds=time.monotonic()-start,
                train=host(tev(learner.params,jax.random.fold_in(evalkey,2))),evaluation=host(val(learner.params,evalkey)),
                greedy=host(val(learner.params,evalkey,True)),episodes=int(interval[0]),successful_episodes=int(interval[1]),
                online_success=float(interval[1]/max(interval[0],1)),external_return=float(interval[2]/max(interval[0],1)),
                deadlock_frequency=dead/max(interval[0],1),terminal_boxes=boxes/max(interval[0],1),metrics=agg)
            if early_deadlock:
                row['early_deadlocks']=early_count
                row['timeouts']=row['episodes']-row['successful_episodes']-early_count
                assert row['timeouts']>=0
                early_count=0
            rows.append(row);metrics_list=[];dead=boxes=0
            if start_curriculum:
                row['start_phase']=phase
            if (start_curriculum or track_long) and threshold and (threshold%50_000==0 or row['greedy']['success_rate']>0):
                with (path/f'learner_{threshold}.pkl').open('wb') as handle:
                    pickle.dump(jax.device_get(learner),handle)
            save(path/'progress.json',dict(config=config,history=rows))
            print(name,threshold,'eval',row['evaluation']['success_rate'],'train',row['train']['success_rate'],flush=True)
        change=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,learner.params,initial)))
        with (path/'policy.pkl').open('wb') as f:pickle.dump(jax.device_get(learner),f)
        save(path/'result.json',dict(config=config,history=rows,parameter_change_norm=change,completed=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--steps',type=int,default=50000)
    p.add_argument('--out',default='results/diagnostics');p.add_argument('--encoder',default='mlp');p.add_argument('--reward',default='sparse');p.add_argument('--reset',default='explicit')
    transfer=p.add_mutually_exclusive_group()
    transfer.add_argument('--ppo-features',action='store_true')
    transfer.add_argument('--ppo-actor',action='store_true')
    p.add_argument('--donor-path',type=Path)
    p.add_argument('--early-deadlock',action='store_true')
    p.add_argument('--start-curriculum',action='store_true')
    p.add_argument('--track-long',action='store_true',help='Save intermediate evaluations and policies during long control runs.')
    a=p.parse_args();run(a.task,a.lr,a.seeds,a.steps,a.out,a.encoder,a.reward,a.reset,a.ppo_features,a.ppo_actor,a.donor_path,a.early_deadlock,a.start_curriculum,a.track_long)
