"""Original frozen Disco103 on fully observable MiniGrid DoorKey, one seed."""
import argparse
import faulthandler
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import signal
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official
from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.doorkey_env import DoorKey, STARTS, MAX_STEPS
from disco_experiments.release_train import collect_fn, atomic_pickle, json_value


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_value)+'\n')
    tmp.replace(path)


def source_hashes():
    files = ['disco_experiments/doorkey_env.py', 'disco_experiments/doorkey_train.py',
             'disco_experiments/doorkey_verify.py', 'disco_experiments/release_train.py',
             'disco_experiments/compact_replay.py', 'disco_experiments/agents.py',
             'vendor/disco_rl/disco_rl/agent.py', 'vendor/disco_rl/disco_rl/networks/nets.py',
             'vendor/disco_rl/disco_rl/update_rules/disco.py']
    return {name: digest(ROOT/name) for name in files}


def build(config, batch=None, eval_mode=False):
    env = DoorKey(batch or config['actor_streams'], eval_mode)
    settings = official.get_settings_disco()
    assert settings.learning_rate == config['learning_rate']
    agent = official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=settings, batch_axis_name=None)
    return env, agent


def evaluator(agent):
    env = DoorKey(len(STARTS), eval_mode=True)

    @jax.jit
    def evaluate(params, key, random_policy=False, greedy=False):
        key, ekey, akey = jax.random.split(key, 3)
        s, ts = env.reset_ids(ekey, jnp.arange(len(STARTS)))
        actor = agent.initial_actor_state(akey)
        def step(carry, key):
            s, ts, actor = carry
            akey, rkey = jax.random.split(key)
            ats, actor = agent.actor_step(params, akey, ts, actor)
            actions = jnp.where(greedy, jnp.argmax(ats.logits, -1), ats.actions)
            actions = jnp.where(random_policy, jax.random.randint(rkey, (len(STARTS),), 0, 7), actions)
            s, ts = env.step(s, actions.astype(jnp.int32))
            return (s, ts, actor), None
        (s, _, _), _ = jax.lax.scan(step, (s, ts, actor), jax.random.split(key, MAX_STEPS))
        return dict(solves=s.solves, returns=s.returns, lengths=s.t,
                    picked=s.picked, unlocked=s.unlocked, finished=s.last)
    return evaluate


def evaluate_banks(score, params, banks=32, random_policy=False, greedy=False):
    rows = []
    for i in range(banks):
        key = jax.random.fold_in(jax.random.PRNGKey(274400), i)
        row = jax.device_get(score(params, key, random_policy, greedy))
        assert np.all(row['finished'])
        rows.append({k:np.asarray(v).tolist() for k,v in row.items() if k!='finished'})
    count = banks * len(STARTS)
    solved = sum(sum(r['solves']) for r in rows)
    return dict(episodes=count, solves=solved, success_rate=solved/count,
        mean_return=float(np.mean([r['returns'] for r in rows])),
        mean_length=float(np.mean([r['lengths'] for r in rows])),
        key_pickup_rate=float(np.mean([r['picked'] for r in rows])),
        door_unlock_rate=float(np.mean([r['unlocked'] for r in rows])), banks=rows)


def finish_collection(env, agent):
    def select(mask, new, old):
        return jax.tree.map(lambda a,b:jnp.where(mask.reshape((mask.size,)+(1,)*(a.ndim-1)),a,b),new,old)
    @jax.jit
    def finish(params, actor, es, ts, key, left):
        def step(carry):
            actor, es, ts, key, left = carry
            key, akey = jax.random.split(key)
            ats, new_actor = agent.actor_step(params, akey, ts, actor)
            physical = ~es.last
            accept = jnp.cumsum(physical.astype(jnp.int32)) <= left
            new_es, new_ts = env.step(es, ats.actions)
            return (select(accept,new_actor,actor),select(accept,new_es,es),
                    select(accept,new_ts,ts),key,left-jnp.sum(physical & accept))
        return jax.lax.while_loop(lambda c:c[-1]>0,step,(actor,es,ts,key,left))[:-1]
    return finish


def mirror_checkpoint(output, durable, steps):
    """Closed local checkpoint -> new immutable object; no rename on object storage."""
    if durable is None:
        return
    durable.mkdir(parents=True, exist_ok=True)
    name = f'checkpoint_{steps:09d}.pkl'
    target = durable/name
    expected = digest(output/'checkpoint.pkl')
    for attempt in range(3):
        try:
            shutil.copyfile(output/'checkpoint.pkl',target)
            if digest(target) != expected:
                raise IOError('Durable checkpoint checksum mismatch')
            (durable/'checkpoint_latest.json').write_text(json.dumps(
                dict(file=name,sha256=expected,physical_steps=steps))+'\n')
            for file in ('progress.json','config.json','manifest.json'):
                if (output/file).exists():
                    shutil.copyfile(output/file,durable/file)
            for old in sorted(durable.glob('checkpoint_*.pkl'))[:-2]:
                old.unlink()
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def train(config, output, durable):
    if jax.devices()[0].platform != 'gpu':
        raise RuntimeError('Training/evaluation must run on Runpod with JAX_PLATFORMS=cuda')
    output.mkdir(parents=True, exist_ok=True)
    env, agent = build(config)
    eta = load_disco103()
    spec,_ = jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(spec)==jax.tree.structure(eta)
    for a,b in zip(jax.tree.leaves(spec),jax.tree.leaves(eta),strict=True):
        assert a.shape==b.shape and a.dtype==b.dtype
    assert weight_sha256()=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    manifest = dict(config=config,rule_sha256=weight_sha256(),source_hashes=source_hashes(),
        device=jax.devices()[0].device_kind,jax=jax.__version__,
        xla_flags=os.environ.get('XLA_FLAGS',''),
        algorithm='Unmodified released Disco103 settings, architecture, heads, optimizer and frozen rule',
        observation='FullyObsWrapper image, lossless one-hot object/color/state, one frame; constant mission omitted',
        environment='Native DoorKey5x5 dynamics and procedural uniform distribution, JAX adapter verified against MiniGrid',
        evaluation='Every one of 48 native starting configurations; independent action banks. Same task distribution, no unseen-layout claim.',
        step_count='Physical actions only; explicit reset transitions and evaluation are excluded',
        outer_updates=0)
    if (output/'manifest.json').exists():
        assert json.loads((output/'manifest.json').read_text())==manifest
    save_json(output/'manifest.json',manifest)
    save_json(output/'config.json',config)
    save_json(output/'agent_settings.json',agent.settings.to_dict())
    collect=collect_fn(env,agent,config['rollout_length'])
    finish=finish_collection(env,agent)
    score=evaluator(agent)
    @jax.jit
    def learn(learner,batch,key):
        new,_,logs=agent.learner_step(key,batch,learner,batch.first_state(time_axis=0),eta,is_meta_training=False)
        return new,{name:logs[name] for name in ('global_update_norm','global_gradient_norm','total_loss','entropy')}
    key,lkey,akey,ekey=jax.random.split(jax.random.PRNGKey(config['seed']),4)
    learner=jax.jit(agent.initial_learner_state)(lkey)
    initial=jax.device_get(learner.params)
    actor=agent.initial_actor_state(akey)
    es,ts=jax.jit(env.reset)(ekey)
    replay=CompactReplay(config['replay_capacity'],17000+config['seed'])
    updates=collections=tail=0
    history=[]; prior=0.;controls=None
    checkpoint=output/'checkpoint.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as handle: p=pickle.load(handle)
        assert p['manifest']==manifest
        learner,actor,es,ts,key=jax.device_put(p['state'])
        replay,initial,history=p['replay'],p['initial'],p['history']
        updates,collections,tail=p['updates'],p['collections'],p['tail_moves']
        prior,controls=p['seconds'],p['controls']
    started=time.monotonic()
    elapsed=lambda:prior+time.monotonic()-started
    if controls is None:
        controls=dict(random=evaluate_banks(score,initial,config['evaluation_banks'],True),
                      untrained=evaluate_banks(score,initial,config['evaluation_banks']))
        save_json(output/'controls.json',controls)
        print('Controls',json.dumps({k:{m:v[m] for m in ('solves','episodes','success_rate')} for k,v in controls.items()}),flush=True)
    def save():
        atomic_pickle(checkpoint,dict(manifest=manifest,state=jax.device_get((learner,actor,es,ts,key)),
            replay=replay,initial=initial,history=history,updates=updates,collections=collections,
            tail_moves=tail,seconds=elapsed(),controls=controls))
    target=config['training_steps']
    thresholds=sorted({0,25000,100000,250000,500000,target}|set(range(config['evaluation_every'],target,config['evaluation_every'])))
    moves=int(np.asarray(es.steps).sum())
    next_save=(moves//config['checkpoint_every']+1)*config['checkpoint_every']
    next_log=(moves//50000+1)*50000
    while True:
        if len(history)<len(thresholds) and moves>=thresholds[len(history)]:
            result=evaluate_banks(score,learner.params,4)
            row=dict(threshold=thresholds[len(history)],physical_steps=moves,updates=updates,
                seconds=elapsed(),training_solves=int(np.asarray(es.solves).sum()),
                evaluation={k:v for k,v in result.items() if k!='banks'})
            history.append(row);save_json(output/'progress.json',history)
            print('Evaluation',json.dumps(row),flush=True)
            save()
        if moves>=next_save or moves==target:
            save();mirror_checkpoint(output,durable,moves)
            next_save=(moves//config['checkpoint_every']+1)*config['checkpoint_every']
        if moves==target:
            break
        if target-moves>=config['actor_streams']*config['rollout_length']:
            key,ckey,lkey=jax.random.split(key,3)
            actor,es,ts,rollout,_,_=collect(learner.params,actor,es,ts,ckey)
            replay.add(rollout)
            if replay.size>=config['replay_batch']:
                learner,logs=learn(learner,replay.sample(config['replay_batch']),lkey)
                metrics={k:float(v) for k,v in jax.device_get(logs).items()}
                if not all(np.isfinite(v) for v in metrics.values()):
                    save();raise FloatingPointError(metrics)
                updates+=1
            collections+=1
        else:
            tail=target-moves
            actor,es,ts,key=finish(learner.params,actor,es,ts,key,jnp.int32(tail))
        new_moves=int(np.asarray(es.steps).sum())
        assert moves<new_moves<=target
        moves=new_moves
        if moves>=next_log:
            print(json.dumps(dict(physical_steps=moves,target=target,updates=updates,
                seconds=elapsed(),training_solves=int(np.asarray(es.solves).sum()))),flush=True)
            next_log=(moves//50000+1)*50000
    host=jax.device_get(learner)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(host))
    warmup=(config['replay_batch']+config['actor_streams']-1)//config['actor_streams']-1
    assert updates==max(0,collections-warmup)
    assert weight_sha256()==manifest['rule_sha256']
    change=float(np.sqrt(sum(np.square(np.asarray(a)-np.asarray(b)).sum()
        for a,b in zip(jax.tree.leaves(initial),jax.tree.leaves(host.params),strict=True))))
    assert change>0
    atomic_pickle(output/'policy.pkl',host.params)
    final=evaluate_banks(score,host.params,config['evaluation_banks'])
    greedy=evaluate_banks(score,host.params,1,greedy=True)
    save_json(output/'result.json',dict(completed=True,physical_steps=moves,updates=updates,
        collections=collections,tail_moves=tail,seconds=elapsed(),seed=config['seed'],outer_updates=0,
        training_episodes=int(np.asarray(es.episodes).sum()),training_solves=int(np.asarray(es.solves).sum()),
        policy_sha256=digest(output/'policy.pkl'),checkpoint_sha256=digest(checkpoint),
        learner_finite=True,parameter_change_l2=change,rule_sha256=weight_sha256(),
        sampled=final,greedy=greedy))
    print('TRAINING_COMPLETE',json.dumps({k:final[k] for k in ('solves','episodes','success_rate','mean_return')}),flush=True)


def main():
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1,all_threads=True)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--durable',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(json.loads(args.config.read_text()),args.output,args.durable)


if __name__=='__main__':
    main()
