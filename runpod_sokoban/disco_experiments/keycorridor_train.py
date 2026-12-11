"""Small, bounded Key Corridor transfer experiment with native Disco103."""
from disco_experiments.keycorridor_agent import build_from_config
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import jax
import numpy as np
import psutil
from disco_experiments.keycorridor_env import KeyCorridorBatch
from disco_experiments.minatar_train import compact_actor,collect,comparison
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.release_train import atomic_pickle,json_value
from disco_experiments.runner import metadata,save_json


def evaluate(params,agent,act,config,mode='sampled',seeds=None):
    seeds=list(seeds) if seeds is not None else list(range(config['development_seed_start'],
        config['development_seed_start']+config['evaluation_episodes']))
    scores=[];lengths=[];milestones=[];timeouts=[]
    for offset in range(0,len(seeds),config['evaluation_batch']):
        selected=seeds[offset:offset+config['evaluation_batch']]
        env=KeyCorridorBatch(config['env_id'],len(selected),seeds=selected,eval_mode=True)
        key=jax.random.PRNGKey(73000+selected[0]);rng=np.random.default_rng(83000+selected[0])
        actor=agent.initial_actor_state(jax.random.PRNGKey(13))
        for _ in range(env.max_steps):
            if mode=='random':actions=rng.integers(7,size=len(selected),dtype=np.int32)
            else:
                key,akey=jax.random.split(key);ats,actor=act(params,akey,env.ts,actor)
                actions=np.asarray(ats.actions if mode=='sampled' else np.argmax(ats.logits,axis=-1))
            env.step(actions)
            if env.last.all():break
        assert env.last.all()
        scores.extend(env.scores().tolist());lengths.extend(env.lengths().tolist())
        milestones.extend(env.milestones().tolist());timeouts.extend(env.final_truncated.tolist())
    values=np.asarray(scores);phases=np.asarray(milestones)
    return dict(mean_return=float(values.mean()),success_rate=float((values>0).mean()),
        success_count=int((values>0).sum()),episodes=len(scores),returns=scores,lengths=lengths,seeds=seeds,
        key_seen_rate=float(phases[:,0].mean()),key_picked_rate=float(phases[:,1].mean()),
        door_unlocked_rate=float(phases[:,2].mean()),milestones=milestones,timeout_count=sum(timeouts))


def validate_continuation(config,previous):
    """Only budget and evaluation frequency may change on exact continuation."""
    mutable={'physical_steps','wall_limit_seconds','evaluate_every_steps'}
    if {k:v for k,v in config.items() if k not in mutable}!={k:v for k,v in previous.items() if k not in mutable}:
        raise ValueError('Continuation must preserve environment, learner and sampling parameters')
    if config['physical_steps']<previous['physical_steps']:
        raise ValueError('Continuation cannot reduce the step target')


def restore_checkpoint(path,config,continuation=False):
    with Path(path).open('rb') as f:p=pickle.load(f)
    if continuation:validate_continuation(config,p['config'])
    elif config!=p['config']:raise ValueError('Saved run config differs')
    return p


def run(config,output,continue_from=None):
    cadence=config.get('learn_every_rollouts',1)
    if not isinstance(cadence,int) or isinstance(cadence,bool) or cadence<1:
        raise ValueError('learn_every_rollouts must be a positive integer')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if continue_from and Path(continue_from).resolve()==output.resolve():
        raise ValueError('Use a separate output directory to preserve the source run')
    manifest=output/'manifest.json';start=time.perf_counter()
    if manifest.exists():assert json.loads(manifest.read_text())['config']==config
    else:
        save_json(manifest,dict(config=config,hardware=metadata(),scope='One-seed development pilot, not a confirmed baseline',
            minigrid_commit='64e1eaec904bc35e7de041167274e2c0dfe541d2',rule_sha256=weight_sha256(),
            architecture='Full released MLP512x512/action-LSTM128, all seven-action heads, frozen Disco103 and lifetime meta-memory',
            observations='Default7x7 partial image, lossless official one-hot encoding plus public direction and mission color/type;1001 binary values; single frame; no privileged state or action mask',
            episode_ends='Default270-step finite episode; success and native timeout both LAST/discount0 in minimal Disco API; raw terminated/truncated logged separately',
            milestones='Logging only: key visible, key carried, target door unlocked; never rewards, observations or replay hints',
            level_seeds=dict(training=[0,config.get('training_seed_count',1000000)-1],development_start=config['development_seed_start'],final_reserved=[5000000,5000127]),
            scope_of_transfer='MinAtar hyperparameters used as one informed starting point; no claim they are tuned for Key Corridor',
            continuation=str(continue_from) if continue_from else None))
        snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
        for name in ['keycorridor_train.py','keycorridor_env.py','minatar_train.py','compact_replay.py','keycorridor_agent.py']:
            (snapshot/name).write_bytes((Path(__file__).parent/name).read_bytes())
    if (output/'result.json').exists() and json.loads((output/'result.json').read_text()).get('completed'):
        print('Already completed',output,flush=True);return
    env=KeyCorridorBatch(config['env_id'],config['actor_streams'],seed=config['seed'],
        training_seed_count=config.get('training_seed_count',1000000))
    agent=build_from_config(env,config);eta=load_disco103()
    expected,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(expected)==jax.tree.structure(eta)
    for x,y in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)):assert x.shape==y.shape and x.dtype==y.dtype
    save_json(output/'agent_settings.json',json.loads(json.dumps(agent.settings.to_dict(),default=json_value)))
    act=compact_actor(agent)
    @jax.jit
    def learn(learner,batch,key):
        new,_,logs=agent.learner_step(rng=key,rollout=batch,learner_state=learner,
            agent_net_state={},update_rule_params=eta,is_meta_training=False)
        names=['total_loss','global_gradient_norm','global_update_norm','entropy','q_loss','pi_loss','agent_q_mean','pi_hat_entropy']
        return new,{k:logs[k] for k in names}
    key,lkey,akey=jax.random.split(jax.random.PRNGKey(config['seed']),3)
    learner=jax.jit(agent.initial_learner_state)(lkey);initial=jax.device_get(learner.params)
    actor=agent.initial_actor_state(akey);assert not jax.tree.leaves(actor)
    replay=CompactReplay(config['replay_capacity'],17000+config['seed'])
    updates=processed=collections=0;history=[];controls=None;prior=0.;metrics={}
    checkpoint=output/'checkpoint.pkl'
    restore=checkpoint if checkpoint.exists() else Path(continue_from)/'checkpoint.pkl' if continue_from else None
    if restore:
        p=restore_checkpoint(restore,config,continuation=restore!=checkpoint)
        if restore!=checkpoint:
            with restore.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            save_json(output/'continuation.json',dict(source=str(restore.resolve()),source_checkpoint_sha256=digest,
                starting_physical_steps=p['env'].steps,starting_updates=p['updates'],
                changes={k:dict(before=p['config'][k],after=v) for k,v in config.items() if p['config'][k]!=v},
                restored='Full learner parameters, optimizer, target/meta-memory, actor, all RNGs, environment, replay, initial agent and evaluation history'))
        learner,actor,key=jax.device_put((p['learner'],p['actor'],p['key']))
        env,replay,initial=p['env'],p['replay'],p['initial']
        updates,processed,history=p['updates'],p['processed'],p['history']
        # All legacy runs used cadence1; their collection count is exact from
        # completed updates plus the replay warmup collections.
        warmup_collections=int(np.ceil(max(config['replay_batch'],config['replay_min_trajectories'])/config['actor_streams']))
        collections=p.get('collections',updates+warmup_collections-1)
        controls,prior=p['controls'],p['elapsed_seconds']
        metrics=p.get('metrics',{})
        print('Exact continuation at',env.steps,'physical steps;',updates,'updates',flush=True)
    if controls is None:
        controls={'random':evaluate(learner.params,agent,act,config,'random'),
            'untrained':evaluate(learner.params,agent,act,config)}
    save_json(output/'controls.json',controls)
    print('Controls',json.dumps({k:{m:v[m] for m in ['mean_return','success_rate','key_picked_rate','door_unlocked_rate']} for k,v in controls.items()}),flush=True)
    def save():
        atomic_pickle(checkpoint,dict(config=config,learner=jax.device_get(learner),actor=jax.device_get(actor),
            key=jax.device_get(key),env=env,replay=replay,initial=initial,updates=updates,processed=processed,
            collections=collections,
            metrics=metrics,
            history=history,controls=controls,elapsed_seconds=prior+time.perf_counter()-start))
        save_json(output/'training_events.json',env.finished_events)
    def record():
        evaluation=evaluate(learner.params,agent,act,config)
        recent=env.finished_events[-100:]
        row=dict(physical_steps=env.steps,updates=updates,processed_transitions=processed,
            elapsed_seconds=prior+time.perf_counter()-start,cumulative_training_reward=float(np.sum(env.finished_scores)+env.running_return.sum()),
            collected_rollouts=collections,learn_every_rollouts=cadence,
            training_episodes=len(env.finished_events),training_successes=sum(x['success'] for x in env.finished_events),
            recent_milestone_rates={k:float(np.mean([x[k] for x in recent])) if recent else 0. for k in ['key_seen','key_picked','door_unlocked','success']},
            evaluation=evaluation,comparison=comparison(evaluation,controls),metrics=metrics,
            rss_mib=psutil.Process().memory_info().rss/2**20)
        history.append(row);save_json(output/'progress.json',dict(config=config,history=history))
        print(json.dumps({k:v for k,v in row.items() if k not in ['evaluation','comparison','metrics']}|
            dict(evaluation_success_rate=evaluation['success_rate'],evaluation_mean=evaluation['mean_return'],**metrics)),flush=True)
    next_eval=(env.steps//config['evaluate_every_steps']+1)*config['evaluate_every_steps']
    last_save=last_log=time.perf_counter()
    while env.steps<config['physical_steps'] and time.perf_counter()-start<config['wall_limit_seconds']:
        key,ckey,lkey=jax.random.split(key,3)
        actor,rollout=collect(env,act,learner.params,actor,ckey,config['training_transitions'])
        collections+=1
        replay.add(rollout)
        if replay.size<max(config['replay_batch'],config['replay_min_trajectories']):continue
        if collections%cadence==0:
            batch=replay.sample(config['replay_batch']);learner,logs=learn(learner,batch,lkey)
            metrics={k:float(v) for k,v in jax.device_get(logs).items()}
            if not all(np.isfinite(v) for v in metrics.values()):save();raise FloatingPointError(metrics)
            updates+=1;processed+=int(batch.discounts[:-1].sum())
        if env.steps>=next_eval:
            record();save();last_save=time.perf_counter();next_eval+=config['evaluate_every_steps']
        if time.perf_counter()-last_log>=45:
            print(json.dumps(dict(physical_steps=env.steps,updates=updates,seconds=time.perf_counter()-start,
                successes=sum(x['success'] for x in env.finished_events),key_picked=sum(x['key_picked'] for x in env.finished_events),
                doors_unlocked=sum(x['door_unlocked'] for x in env.finished_events))),flush=True)
            last_log=time.perf_counter()
        if time.perf_counter()-last_save>=90:save();last_save=time.perf_counter()
    if not history or history[-1]['physical_steps']!=env.steps:record()
    save()
    result=dict(completed=env.steps>=config['physical_steps'],physical_steps=env.steps,updates=updates,
        parameters=sum(x.size for x in jax.tree.leaves(learner.params)),elapsed_seconds=prior+time.perf_counter()-start,
        final=history[-1],controls=controls,scope='One-seed pilot; no final test scored',
        checkpoint_sha256=hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest())
    save_json(output/'result.json',result)
    print('Finished',json.dumps({k:v for k,v in result.items() if k not in ['final','controls']}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--continue-from')
    args=p.parse_args();run(json.loads(Path(args.config).read_text()),args.output,args.continue_from)


if __name__=='__main__':main()
