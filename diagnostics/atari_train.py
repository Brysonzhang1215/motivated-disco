"""Bounded actual-Atari RAM test of the unmodified released Disco103 learner."""
import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from disco_rl import agent as official, types
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.release_train import Replay, atomic_pickle
from diagnostics.atari_env import AtariBatch


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def build(env):
    return official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(),
        agent_settings=official.get_settings_disco(),batch_axis_name=None)


def actor_fn(agent):
    def actor(params,key,ts,state):
        result,state=agent.actor_step(params,key,ts,state)
        return result.replace(agent_outs={'logits':result.logits}),state
    return jax.jit(actor)


def collect(env,act,params,state,key,length=28):
    records=[];keys=jax.random.split(key,length+1)
    for rng in keys[:-1]:
        ats,state=act(params,rng,env.ts,state);ats=jax.device_get(ats)
        records.append(ats);env.step(np.asarray(ats.actions))
    bootstrap,_=act(params,keys[-1],env.ts,state)
    records.append(jax.device_get(bootstrap))
    return state,types.ActorRollout.from_timestep(jax.tree.map(lambda *x:np.stack(x),*records))


def learner_fn(agent,eta):
    def learn(learner,batch,rng):
        new,_,logs=agent.learner_step(rng=rng,rollout=batch,learner_state=learner,
            agent_net_state={},update_rule_params=eta,is_meta_training=False)
        before,_=agent.unroll_net(learner.params,{},batch)
        after,_=agent.unroll_net(new.params,{},batch)
        old=jax.nn.log_softmax(before['logits'][:-1]);updated=jax.nn.log_softmax(after['logits'][:-1])
        target=jax.nn.log_softmax(logs['meta_out']['pi'])
        mask=(batch.discounts[:-1]>0).astype(jnp.float32);den=jnp.maximum(mask.sum(),1)
        average=lambda x:(x*mask).sum()/den
        metrics={k:logs[k] for k in ('total_loss','global_gradient_norm','global_update_norm',
            'entropy','pi_hat_entropy','pi_loss','q_loss','agent_q_mean','q_target')}
        metrics.update(policy_kl=average((jnp.exp(old)*(old-updated)).sum(-1)),
            target_policy_kl=average((jnp.exp(target)*(target-old)).sum(-1)),
            actual_parameter_delta_norm=optax.global_norm(jax.tree.map(lambda a,b:a-b,new.params,learner.params)),
            finite=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves((new,logs['meta_out']))])))
        return new,metrics
    return jax.jit(learn)


def evaluate(params,agent,act,seeds,mode='sampled',policy_seed=0):
    env=AtariBatch(batch_size=len(seeds),seeds=seeds,eval_mode=True)
    actor=agent.initial_actor_state(jax.random.PRNGKey(12))
    key=jax.random.PRNGKey(policy_seed+73000);rng=np.random.default_rng(policy_seed+83000)
    try:
        for _ in range(env.episode_cap):
            if mode=='random':actions=rng.integers(env.num_actions,size=env.batch_size,dtype=np.int32)
            elif mode=='always_fire':actions=np.full(env.batch_size,1,np.int32)
            else:
                key,ak=jax.random.split(key);ats,actor=act(params,ak,env.ts,actor)
                actions=np.asarray(ats.actions)
            env.step(actions)
            if env.last.all():break
        assert env.last.all(),'Evaluation episode incomplete'
        return dict(mean_return=float(env.scores().mean()),median_return=float(np.median(env.scores())),
            std_return=float(env.scores().std(ddof=1)),returns=env.scores().astype(float).tolist(),
            lengths=env.lengths().tolist(),seeds=list(map(int,seeds)),
            truncated_episodes=int(env.truncated.sum()),emulator_frames=int(env.frames),
            agent_decisions=int(env.steps),mode=mode)
    finally:env.close()


def paired(trained,baseline):
    assert trained['seeds']==baseline['seeds']
    delta=np.asarray(trained['returns'])-baseline['returns']
    rng=np.random.default_rng(925721)
    bootstrap=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
    return dict(mean_difference=float(delta.mean()),paired_bootstrap_95_ci=np.quantile(bootstrap,[.025,.975]).tolist(),
        caveat='Paired evaluation-episode uncertainty for one training seed; not training-seed replication')


def run(seed,budget,out,eval_episodes=32,test_episodes=64,wall_seconds=1800):
    out=Path(out)/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():
        record=json.loads((out/'result.json').read_text())
        if record['completed']:return record
        raise RuntimeError('Existing incomplete output; preserve it and use another output root')
    config=dict(game='ALE/SpaceInvaders-v5',seed=seed,agent_decisions_budget=budget,
        observation='128-byte RAM normalized /255; four stacked frames, 512 floats',
        frameskip=4,sticky_action_probability=.25,full_action_space=False,
        reward='Unclipped native external score; no shaping or intrinsic reward',
        actor_streams=8,rollout_transitions=28,replay_batch=64,replay_capacity=1024,
        learning_rate=.0003,discount=.997,retrace_lambda=.95,
        evaluation_episodes=eval_episodes,heldout_test_episodes=test_episodes,
        episode_cap_agent_decisions=27000,wall_limit_seconds=wall_seconds,
        official_commit='9059a29f7121d60948f25ef165e08e050e9399c8',
        weights_sha256=weight_sha256(),scope='Short actual Atari RAM diagnostic; not a reproduction of a pixel-Atari benchmark')
    save(out/'config.json',config)
    env=AtariBatch(batch_size=8,seed=100+seed);agent=build(env);eta=load_disco103()
    expected,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(expected)==jax.tree.structure(eta)
    assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)))
    assert len(jax.tree.leaves(eta))==42
    act=actor_fn(agent);learn=learner_fn(agent,eta)
    key,lk,ak=jax.random.split(jax.random.PRNGKey(seed),3)
    learner=jax.jit(agent.initial_learner_state)(lk);actor=agent.initial_actor_state(ak)
    initial=jax.device_get(learner);assert not jax.tree.leaves(actor)
    replay=Replay(1024,17000+seed);history=[];updates=[];start=time.monotonic();last_log=start
    dev_seeds=list(range(2100000,2100000+eval_episodes))
    test_seeds=list(range(3100000,3100000+test_episodes))
    controls={mode:evaluate(initial.params,agent,act,dev_seeds,mode,seed) for mode in ('random','always_fire')}
    controls['untrained']=evaluate(initial.params,agent,act,dev_seeds,'sampled',seed)
    save(out/'controls.json',controls)
    print('ATARI_CONTROLS',seed,{k:v['mean_return'] for k,v in controls.items()},flush=True)
    thresholds=sorted(set([0]+[x for x in (100000,250000,500000,budget) if x<=budget]))
    interval=[]
    def checkpoint():
        atomic_pickle(out/'checkpoint.pkl',dict(config=config,learner=jax.device_get(learner),
            actor=jax.device_get(actor),key=jax.device_get(key),
            agent_decisions=env.steps,emulator_frames=env.frames,updates=len(updates),
            note='Learner checkpoint, not exact emulator/replay resume; original training output preserved'))
        save(out/'updates.json',updates)
        save(out/'training_episodes.json',env.finished_episodes)
    try:
        for threshold in thresholds:
            while env.steps<threshold and time.monotonic()-start<wall_seconds:
                key,ck,uk=jax.random.split(key,3)
                actor,rollout=collect(env,act,learner.params,actor,ck);replay.add(rollout)
                if replay.size<64:continue
                learner,logs=learn(learner,replay.sample(64),uk)
                metrics={k:float(v) for k,v in jax.device_get(logs).items()}
                if not all(np.isfinite(v) for v in metrics.values()) or metrics['finite']!=1:
                    checkpoint();raise FloatingPointError(metrics)
                assert metrics['actual_parameter_delta_norm']>0
                row=dict(agent_decisions=env.steps,emulator_frames=env.frames,update=len(updates),**metrics)
                updates.append(row);interval.append(metrics)
                if time.monotonic()-last_log>=40:
                    checkpoint();print('ATARI_PROGRESS',seed,env.steps,'updates',len(updates),
                        'seconds',round(time.monotonic()-start),'entropy',metrics['entropy'],flush=True);last_log=time.monotonic()
            evaluation=controls['untrained'] if threshold==0 else evaluate(learner.params,agent,act,dev_seeds,'sampled',seed)
            metrics={k:float(np.mean([m[k] for m in interval])) for k in interval[0]} if interval else {}
            row=dict(agent_decisions=env.steps,emulator_frames=env.frames,updates=len(updates),
                evaluation=evaluation,metrics=metrics,seconds=time.monotonic()-start,
                training_episodes=len(env.finished_scores),
                recent_training_mean_return=float(np.mean(env.finished_scores[-100:])) if env.finished_scores else None)
            history.append(row);interval=[]
            save(out/'progress.json',dict(config=config,controls=controls,history=history))
            checkpoint();print('ATARI_EVAL',seed,env.steps,'mean',evaluation['mean_return'],'updates',len(updates),flush=True)
            if env.steps< threshold:break
        heldout={mode:evaluate(initial.params,agent,act,test_seeds,mode,seed) for mode in ('random','always_fire')}
        heldout['untrained']=evaluate(initial.params,agent,act,test_seeds,'sampled',seed)
        heldout['trained']=evaluate(learner.params,agent,act,test_seeds,'sampled',seed)
        movement=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,learner.params,initial.params)))
        assert weight_sha256()==config['weights_sha256']
        result=dict(config=config,completed=env.steps>=budget,agent_decisions=env.steps,
            emulator_frames=env.frames,updates=len(updates),parameter_change_norm=movement,
            seconds=time.monotonic()-start,controls=controls,history=history,
            heldout_evaluation=heldout,
            heldout_comparisons={name:paired(heldout['trained'],heldout[name]) for name in ('random','always_fire','untrained')},
            all_metrics_finite=True,weights_unchanged=True,
            checkpoint_sha256=hashlib.file_digest((out/'checkpoint.pkl').open('rb'),'sha256').hexdigest())
        save(out/'result.json',result)
        print('ATARI_FINISHED',seed,'scores',{k:v['mean_return'] for k,v in heldout.items()},
            'steps',env.steps,'moved',movement,flush=True)
        return result
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--steps',type=int,default=500000);p.add_argument('--out',default='results/atari')
    p.add_argument('--eval-episodes',type=int,default=32);p.add_argument('--test-episodes',type=int,default=64)
    p.add_argument('--wall-seconds',type=int,default=1800)
    a=p.parse_args()
    for seed in a.seeds:run(seed,a.steps,a.out,a.eval_episodes,a.test_episodes,a.wall_seconds)
