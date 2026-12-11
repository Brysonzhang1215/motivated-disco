"""Stage 1: unchanged official Disco103 architecture, replay and CPU execution."""
import argparse
import dataclasses
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from ml_collections import config_dict
from disco_rl import agent as official, types
from disco_rl.environments import jittable_envs
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.runner import metadata, save_json


class Replay:
    """Same uniform FIFO trajectory sampling as the release notebook; packed RAM."""
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.data = None
        self.cursor = self.size = 0

    def add(self, rollout):
        items = jax.tree.map(lambda x: np.swapaxes(np.asarray(x), 0, 1), jax.device_get(rollout))
        count = items.rewards.shape[0]
        if self.data is None:
            self.data = jax.tree.map(lambda x: np.empty((self.capacity,) + x.shape[1:], x.dtype), items)
        indices = (self.cursor + np.arange(count)) % self.capacity
        jax.tree.map(lambda dst, src: dst.__setitem__(indices, src), self.data, items)
        self.cursor = int((self.cursor + count) % self.capacity)
        self.size = min(self.capacity, self.size + count)

    def sample(self, batch):
        indices = self.rng.integers(self.size, size=batch)
        return jax.tree.map(lambda x: np.swapaxes(x[indices], 0, 1), self.data)


def build(task, config):
    settings = official.get_settings_disco()
    settings.learning_rate = config['learning_rate']
    # No local torso substitution: exact released eval-example agent architecture.
    env = jittable_envs.CatchJittableEnvironment(
        config['actor_streams'], config_dict.ConfigDict(dict(rows=task['rows'], columns=task['columns'])))
    agent = official.Agent(single_observation_spec=env.single_observation_spec(),
                           single_action_spec=env.single_action_spec(),
                           agent_settings=settings, batch_axis_name=None)
    return env, agent


def collect_fn(env, agent, length):
    def collect(params, actor_state, es, ts, key):
        def step(carry, rng):
            es, ts, actor = carry
            ats, actor = agent.actor_step(params, rng, ts, actor)
            es, ts = env.step(es, ats.actions)
            return (es, ts, actor), (ats, ts.reward, ts.step_type)
        keys = jax.random.split(key, length + 1)
        (es, ts, actor), (ats, rewards, step_types) = jax.lax.scan(
            step, (es, ts, actor_state), keys[:-1])
        # T transitions and T+1 observations, without stepping a discarded action.
        bootstrap, _ = agent.actor_step(params, keys[-1], ts, actor)
        ats = jax.tree.map(lambda x,y: jnp.concatenate([x,y[None]],0), ats, bootstrap)
        return actor, es, ts, types.ActorRollout.from_timestep(ats), rewards, step_types
    return jax.jit(collect)


def evaluator(task, agent, episodes):
    batch = 64
    if episodes % batch:
        raise ValueError('Evaluation episodes must be divisible by 64')
    env = jittable_envs.CatchJittableEnvironment(
        batch, config_dict.ConfigDict(dict(rows=task['rows'], columns=task['columns'])))
    steps = (task['rows'] - 1) * (episodes // batch)
    def evaluate(params, key, greedy):
        key, ekey, akey = jax.random.split(key,3)
        es, ts = env.reset(ekey)
        actor = agent.initial_actor_state(akey)
        def step(carry, rng):
            es, ts, actor = carry
            ats, actor = agent.actor_step(params, rng, ts, actor)
            action = jnp.where(greedy, jnp.argmax(ats.logits,axis=-1), ats.actions)
            es, ts = env.step(es,action)
            return (es,ts,actor), (ts.reward,ts.step_type)
        _, (rewards, endings) = jax.lax.scan(step,(es,ts,actor),jax.random.split(key,steps))
        return jnp.array([(rewards>0).sum(),(endings==2).sum()],jnp.int32)
    return jax.jit(evaluate)


def atomic_pickle(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        pickle.dump(value,f,protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def json_value(x):
    if dataclasses.is_dataclass(x): return dataclasses.asdict(x)
    if hasattr(x,'to_dict'): return x.to_dict()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)


def run(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    manifest = directory/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['config'] != config:
            raise ValueError('Output config mismatch')
    else:
        save_json(manifest,dict(config=config,hardware=metadata(),
            protocol='Official Disco103 eval architecture and replay; JIT on one CPU; gap-free T+1 collector',
            weights='frozen released update rule; fresh agent policies trained'))
    eta = load_disco103()
    for task in config['tasks']:
        env, agent = build(task,config)
        # Validate every released parameter tensor before training.
        spec,_ = jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
        assert jax.tree.structure(spec)==jax.tree.structure(eta)
        for a,b in zip(jax.tree.leaves(spec),jax.tree.leaves(eta)):
            assert a.shape==b.shape and a.dtype==b.dtype
        settings = json.loads(json.dumps(agent.settings.to_dict(),default=json_value))
        save_json(directory/(task['name']+'_agent_settings.json'),settings)
        collect = collect_fn(env,agent,config['training_transitions'])
        learn = jax.jit(lambda learner, rollout, actor, key: agent.learner_step(
            rng=key,rollout=rollout,learner_state=learner,agent_net_state=actor,
            update_rule_params=eta,is_meta_training=False))
        evaluate = evaluator(task,agent,config['evaluation_episodes'])
        for seed in config['seeds']:
            stem = directory/f"{task['name']}__seed{seed}"
            if stem.with_suffix('.json').exists() and json.loads(stem.with_suffix('.json').read_text())['completed']:
                print('Already complete:',stem.name,flush=True)
                continue
            start = time.perf_counter()
            keys = jax.random.split(jax.random.PRNGKey(seed),4)
            learner = jax.jit(agent.initial_learner_state)(keys[0])
            actor = agent.initial_actor_state(keys[1])
            es,ts = jax.jit(env.reset)(keys[2])
            key = keys[3]
            initial = jax.device_get(learner.params)
            replay = Replay(config['replay_capacity'],seed+17000)
            checkpoint = stem.with_suffix('.checkpoint.pkl')
            rows=[]
            iteration=updates=physical=processed=0
            prior_seconds=0.
            initial_eval=None
            if checkpoint.exists():
                # Load trusted project checkpoints only. Replay class has a
                # stable module name because the CLI calls run from __main__.py.
                with checkpoint.open('rb') as f: payload=pickle.load(f)
                if payload['config']!=config: raise ValueError('Checkpoint mismatch')
                learner,actor,es,ts,key = jax.device_put(payload['state'])
                replay=payload['replay']
                rows=payload['rows']
                iteration,updates,physical,processed=payload['counters']
                prior_seconds=payload['elapsed']
                initial_eval=payload['initial_eval']
            eval_key = jax.random.fold_in(jax.random.PRNGKey(44000+seed),1)
            if initial_eval is None:
                initial_eval = {}
                for greedy in [False,True]:
                    catches,n = np.asarray(evaluate(learner.params,eval_key,greedy))
                    assert int(n)==config['evaluation_episodes']
                    initial_eval['greedy' if greedy else 'sampled']=float(catches/n)
            print(f"{stem.name}: full MLP512x512/action-LSTM128; initial={initial_eval}",flush=True)
            last_log=last_save=time.perf_counter()
            recent_catches=recent_episodes=0
            metrics={}
            while updates<config['updates'] and time.perf_counter()-start<config['wall_limit_seconds_per_run']:
                key,ckey,lkey = jax.random.split(key,3)
                actor,es,ts,rollout,rewards,endings = collect(learner.params,actor,es,ts,ckey)
                replay.add(rollout)
                iteration+=1
                physical+=config['training_transitions']*config['actor_streams']
                recent_catches+=int((np.asarray(rewards)>0).sum())
                recent_episodes+=int((np.asarray(endings)==2).sum())
                if replay.size<config['replay_batch']: continue
                batch=replay.sample(config['replay_batch'])
                learner,_,logs=learn(learner,batch,actor,lkey)
                # Materialize only small diagnostics; not the huge meta_out.
                values=jax.device_get({k:logs[k] for k in ['total_loss','global_gradient_norm','global_update_norm']})
                metrics={k:float(v) for k,v in values.items()}
                if not all(np.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError(stem.name)
                processed+=int(np.asarray(batch.discounts[:-1]).sum())
                updates+=1
                if updates%config['evaluation_every']==0 or updates==config['updates']:
                    sampled=np.asarray(evaluate(learner.params,eval_key,False))
                    greedy=np.asarray(evaluate(learner.params,eval_key,True))
                    row=dict(updates=updates,physical_steps=physical,elapsed_seconds=prior_seconds+time.perf_counter()-start,
                             sampled_catch_rate=float(sampled[0]/sampled[1]),greedy_catch_rate=float(greedy[0]/greedy[1]),
                             online_catch_rate=recent_catches/max(recent_episodes,1),
                             rss_mib=psutil.Process().memory_info().rss/2**20,**metrics)
                    rows.append(row)
                    save_json(stem.with_suffix('.progress.json'),dict(initial=initial_eval,history=rows))
                    print(f"{stem.name}: update={updates} steps={physical} sampled={row['sampled_catch_rate']:.3f} greedy={row['greedy_catch_rate']:.3f} seconds={row['elapsed_seconds']:.0f} RSS={row['rss_mib']:.0f}MiB",flush=True)
                    recent_catches=recent_episodes=0
                    last_log=time.perf_counter()
                elif time.perf_counter()-last_log>30:
                    print(f"{stem.name}: update={updates}/{config['updates']} steps={physical}",flush=True)
                    last_log=time.perf_counter()
                if time.perf_counter()-last_save>120:
                    atomic_pickle(checkpoint,dict(config=config,state=jax.device_get((learner,actor,es,ts,key)),
                         replay=replay,rows=rows,counters=(iteration,updates,physical,processed),
                         elapsed=prior_seconds+time.perf_counter()-start,initial_eval=initial_eval))
                    last_save=time.perf_counter()
            final_eval={}
            for greedy in [False,True]:
                counts=np.asarray(evaluate(learner.params,eval_key,greedy))
                final_eval['greedy' if greedy else 'sampled']=dict(catches=int(counts[0]),episodes=int(counts[1]),rate=float(counts[0]/counts[1]))
            host=jax.device_get(learner)
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(host))
            change=float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(jax.tree.leaves(initial),jax.tree.leaves(host.params)))))
            atomic_pickle(stem.with_suffix('.policy.pkl'),dict(config=config,task=task,seed=seed,
                          learner=host,actor=jax.device_get(actor),rng=np.asarray(key)))
            if weight_sha256()!=json.loads(manifest.read_text())['hardware']['disco103_sha256']:
                raise AssertionError('Released weights changed')
            save_json(stem.with_suffix('.json'),dict(task=task,seed=seed,initial=initial_eval,final=final_eval,
                completed=updates==config['updates'],updates=updates,physical_steps=physical,
                valid_training_transitions=processed,realized_reuse=processed/physical,
                wall_seconds=prior_seconds+time.perf_counter()-start,parameter_count=sum(x.size for x in jax.tree.leaves(host.params)),
                parameter_change_l2=change,rss_mib=psutil.Process().memory_info().rss/2**20,history=rows))
            if updates==config['updates']:
                checkpoint.unlink(missing_ok=True)
            else:
                atomic_pickle(checkpoint,dict(config=config,state=jax.device_get((learner,actor,es,ts,key)),
                    replay=replay,rows=rows,counters=(iteration,updates,physical,processed),
                    elapsed=prior_seconds+time.perf_counter()-start,initial_eval=initial_eval))
        del learn,collect,evaluate,agent,env,replay,learner,host,initial
        jax.clear_caches()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/stage1.json')
    parser.add_argument('--output',default='results/stage1')
    args=parser.parse_args()
    run(json.loads(Path(args.config).read_text()),args.output)
