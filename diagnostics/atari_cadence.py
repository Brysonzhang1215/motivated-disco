"""One-factor Atari collection-cadence experiment with exact state checkpoints.

The native rule, architecture, optimizer, LR, reward and uniform replay are reused
from atari_train. Only actor count changes the nominal replay ratio (64/actors).
System-state cloning includes ALE RNG; adapter and NumPy replay RNG are saved.
"""
import argparse
import copy
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

import jax
import numpy as np
import optax

from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.release_train import Replay, atomic_pickle
from diagnostics.atari_env import AtariBatch
from diagnostics.atari_train import build, actor_fn, learner_fn, collect, evaluate, paired, save

WEIGHT_HASH='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
ACTION_NAMES=('NOOP','FIRE','RIGHT','LEFT','RIGHTFIRE','LEFTFIRE')


def expected_updates(collections,actors,batch=64):
    return max(0,int(collections)-math.ceil(batch/actors)+1)


def snapshot_env(env):
    """Clone exact ALE state plus all adapter dynamics and wrapper counters."""
    states=[]
    for game in env.games:
        wrappers=[];wrapper=game
        while wrapper is not wrapper.unwrapped:
            wrappers.append({name:copy.deepcopy(value) for name,value in vars(wrapper).items()
                if name!='env' and isinstance(value,(bool,int,float,str,type(None)))})
            wrapper=wrapper.env
        base=game.unwrapped
        states.append(dict(ale=base.ale.cloneSystemState(),
            numpy_rng=copy.deepcopy(base.np_random.bit_generator.state),
            numpy_seed=getattr(base,'_np_random_seed',None),wrappers=wrappers))
    return dict(adapter=copy.deepcopy({k:v for k,v in vars(env).items() if k!='games'}),
                emulators=states)


def restore_env(env,state):
    if env.batch_size!=len(state['emulators']):raise ValueError('Actor count changed at restore')
    for game,record in zip(env.games,state['emulators']):
        base=game.unwrapped;base.ale.restoreSystemState(record['ale'])
        base.np_random.bit_generator.state=copy.deepcopy(record['numpy_rng'])
        if record['numpy_seed'] is not None:base._np_random_seed=record['numpy_seed']
        wrapper=game
        for saved in record['wrappers']:
            for name,value in saved.items():setattr(wrapper,name,copy.deepcopy(value))
            wrapper=wrapper.env
    vars(env).update(copy.deepcopy(state['adapter']))


def snapshot_replay(replay):
    # Do not serialize uninitialized np.empty capacity rows.
    return dict(capacity=replay.capacity,cursor=replay.cursor,size=replay.size,
        rng=copy.deepcopy(replay.rng.bit_generator.state),
        data=None if replay.data is None else jax.tree.map(lambda x:np.asarray(x[:replay.size]).copy(),replay.data))


def restore_replay(state):
    replay=Replay(state['capacity'],0);replay.cursor=state['cursor'];replay.size=state['size']
    replay.rng.bit_generator.state=copy.deepcopy(state['rng'])
    if state['data'] is not None:
        replay.data=jax.tree.map(lambda x:np.empty((replay.capacity,)+x.shape[1:],x.dtype),state['data'])
        jax.tree.map(lambda dst,src:dst.__setitem__(slice(0,replay.size),src),replay.data,state['data'])
    return replay


def action_statistics(rollout):
    mask=np.asarray(rollout.discounts[:-1])>0
    actions=np.asarray(rollout.actions[:-1])[mask]
    logits=np.asarray(rollout.agent_outs['logits'][:-1],np.float64)[mask]
    p=np.exp(logits-logits.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    counts=np.bincount(actions,minlength=6)
    return dict(counts=counts.tolist(),physical_decisions=int(mask.sum()),
        mean_probabilities=p.mean(0).tolist(),fire_fraction=float(counts[[1,4,5]].sum()/max(1,len(actions))),
        left_without_fire_fraction=float(counts[3]/max(1,len(actions))))


def mean_metrics(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def run(seed,budget,out,actors=2,eval_episodes=32,test_episodes=64,wall_seconds=3600,
        final_rngs=(0,1,2)):
    if actors<1 or actors>64 or 64%actors:raise ValueError('Actor count must divide64')
    folder=Path(out)/f'actors{actors}__seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    config=dict(game='ALE/SpaceInvaders-v5',seed=seed,actor_streams=actors,
        agent_decisions_budget=budget,rollout_transitions=28,replay_batch=64,replay_capacity=1024,
        updates_per_collection=1,nominal_replay_ratio=64/actors,learning_rate=.0003,
        discount=.997,retrace_lambda=.95,frame_stack=4,frameskip=4,sticky_action_probability=.25,
        reward='Native unclipped external score; no intrinsic reward or shaping',
        observation='RAM128 /255; stack4; original released MLP and all heads',
        evaluation_episodes=eval_episodes,heldout_test_episodes=test_episodes,
        dev_policy_rng=0,final_policy_rngs=list(final_rngs),wall_limit_seconds=wall_seconds,
        official_commit='9059a29f7121d60948f25ef165e08e050e9399c8',weights_sha256=weight_sha256(),
        changed_training_factor='Actor count only; one native update per collection',
        checkpoint_format=1)
    assert config['weights_sha256']==WEIGHT_HASH
    checkpoint=folder/'checkpoint.pkl';result_file=folder/'result.json'
    if result_file.exists():
        old=json.loads(result_file.read_text())
        if old['completed'] and old['config']['agent_decisions_budget']>=budget:return old
    env=AtariBatch(batch_size=actors,seed=100+seed);agent=build(env);eta=load_disco103()
    expected,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(expected)==jax.tree.structure(eta)
    assert len(jax.tree.leaves(eta))==42
    assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)))
    act=actor_fn(agent);learn=learner_fn(agent,eta)
    key,lk,ak=jax.random.split(jax.random.PRNGKey(seed),3)
    learner=jax.jit(agent.initial_learner_state)(lk);actor=agent.initial_actor_state(ak)
    initial=jax.device_get(learner.params);replay=Replay(1024,17000+seed)
    updates=[];collections=[];history=[];controls=None;prior_seconds=0.;interval=[];policies=[]
    if checkpoint.exists():
        with checkpoint.open('rb') as handle:state=pickle.load(handle)
        mutable={'agent_decisions_budget','wall_limit_seconds'}
        assert {k:v for k,v in state['config'].items() if k not in mutable}=={k:v for k,v in config.items() if k not in mutable}
        assert budget>=state['config']['agent_decisions_budget']
        restore_env(env,state['environment']);replay=restore_replay(state['replay'])
        learner=jax.device_put(state['learner']);actor=jax.device_put(state['actor']);key=jax.device_put(state['key'])
        initial=state['initial_params'];updates=state['updates'];collections=state['collections']
        history=state['history'];controls=state['controls'];prior_seconds=state['elapsed_seconds']
        policies=state['policies'];interval=state.get('interval_metrics',[])
        print('CADENCE_EXACT_RESUME',actors,seed,env.steps,len(updates),flush=True)
    save(folder/'config.json',config);start=time.monotonic();last_log=start;last_save=start
    dev_seeds=list(range(2100000,2100000+eval_episodes))
    test_seeds=list(range(3100000,3100000+test_episodes))
    def persist():
        payload=dict(config=config,learner=jax.device_get(learner),actor=jax.device_get(actor),
            key=jax.device_get(key),initial_params=initial,environment=snapshot_env(env),
            replay=snapshot_replay(replay),updates=updates,collections=collections,history=history,
            controls=controls,policies=policies,interval_metrics=interval,
            elapsed_seconds=prior_seconds+time.monotonic()-start)
        atomic_pickle(checkpoint,payload)
        save(folder/'updates.json',updates);save(folder/'collections.json',collections)
        save(folder/'training_episodes.json',env.finished_episodes)
        save(folder/'progress.json',dict(config=config,controls=controls,history=history))
    def record(threshold):
        nonlocal interval
        evaluation=controls['untrained'] if not updates else evaluate(learner.params,agent,act,dev_seeds,'sampled',0)
        row=dict(threshold=threshold,agent_decisions=env.steps,emulator_frames=env.frames,
            updates=len(updates),collections=len(collections),evaluation=evaluation,
            recent_training_mean_return=float(np.mean(env.finished_scores[-100:])) if env.finished_scores else None,
            training_episodes=len(env.finished_scores),metrics=mean_metrics(interval),
            seconds=prior_seconds+time.monotonic()-start)
        history.append(row);interval=[]
        path=folder/'policies'/f'at_{threshold}.pkl';path.parent.mkdir(exist_ok=True)
        atomic_pickle(path,dict(learner=jax.device_get(learner),config=config,
            agent_decisions=env.steps,updates=len(updates)))
        policies.append(dict(threshold=threshold,agent_decisions=env.steps,updates=len(updates),path=str(path)))
        print('CADENCE_EVAL',actors,seed,env.steps,'updates',len(updates),'return',evaluation['mean_return'],flush=True)
        persist()
    try:
        if controls is None:
            controls={mode:evaluate(initial,agent,act,dev_seeds,mode,0) for mode in ('random','always_fire')}
            controls['untrained']=evaluate(initial,agent,act,dev_seeds,'sampled',0)
            record(0)
        thresholds=sorted(set([x for x in (100000,250000,500000,budget) if x<=budget]))
        recorded={r['threshold'] for r in history}
        for threshold in thresholds:
            if threshold in recorded:continue
            while env.steps<threshold and time.monotonic()-start<wall_seconds:
                before=env.steps;key,ck,uk=jax.random.split(key,3)
                actor,rollout=collect(env,act,learner.params,actor,ck)
                action=action_statistics(rollout)
                assert action['physical_decisions']==env.steps-before
                collections.append(dict(collection=len(collections)+1,agent_decisions=env.steps,
                    emulator_frames=env.frames,**action))
                replay.add(rollout)
                if replay.size>=64:
                    candidate,logs=learn(learner,replay.sample(64),uk)
                    metrics={k:float(v) for k,v in jax.device_get(logs).items()}
                    if not all(np.isfinite(v) for v in metrics.values()) or metrics['finite']!=1:raise FloatingPointError(metrics)
                    assert metrics['actual_parameter_delta_norm']>0
                    learner=candidate;interval.append(metrics)
                    updates.append(dict(update=len(updates),agent_decisions=env.steps,emulator_frames=env.frames,**metrics))
                assert len(updates)==expected_updates(len(collections),actors)
                now=time.monotonic()
                if now-last_log>=40:
                    print('CADENCE_PROGRESS',actors,seed,env.steps,len(updates),'FIRE',round(action['fire_fraction'],3),flush=True)
                    last_log=now
                if now-last_save>=120:persist();last_save=now
            if env.steps<threshold:break
            record(threshold)
        completed=env.steps>=budget
        persist()
        heldout=[]
        if completed:
            for rng in final_rngs:
                bank={mode:evaluate(initial,agent,act,test_seeds,mode,rng) for mode in ('random','always_fire')}
                bank['untrained']=evaluate(initial,agent,act,test_seeds,'sampled',rng)
                bank['trained']=evaluate(learner.params,agent,act,test_seeds,'sampled',rng)
                heldout.append(dict(policy_rng=rng,evaluations=bank,
                    comparisons={name:paired(bank['trained'],bank[name]) for name in ('random','always_fire','untrained')}))
                print('CADENCE_TEST',actors,seed,rng,{k:v['mean_return'] for k,v in bank.items()},flush=True)
        movement=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,learner.params,initial)))
        assert weight_sha256()==WEIGHT_HASH
        result=dict(config=config,completed=completed,agent_decisions=env.steps,emulator_frames=env.frames,
            updates=len(updates),collections=len(collections),parameter_change_norm=movement,
            history=history,controls=controls,heldout_banks=heldout,
            mean_heldout_return=float(np.mean([r['evaluations']['trained']['mean_return'] for r in heldout])) if heldout else None,
            all_metrics_finite=True,weights_unchanged=True,exact_resume_available=True,
            seconds=prior_seconds+time.monotonic()-start,
            checkpoint_sha256=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest())
        save(result_file,result);return result
    finally:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--actors',type=int,default=2)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);parser.add_argument('--steps',type=int,default=500000)
    parser.add_argument('--out',default='results/atari_cadence');parser.add_argument('--eval-episodes',type=int,default=32)
    parser.add_argument('--test-episodes',type=int,default=64);parser.add_argument('--wall-seconds',type=int,default=3600)
    parser.add_argument('--final-rngs',type=int,nargs='+',default=[0,1,2])
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.steps,args.out,args.actors,args.eval_episodes,args.test_episodes,args.wall_seconds,args.final_rngs)
