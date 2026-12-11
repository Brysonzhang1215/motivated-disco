"""Frozen released Disco103 with local Sokoban environment and training adapters."""
import argparse
import hashlib
import json
import math
import pickle
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
import psutil
from disco_rl import agent as official, optimizers
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.release_train import Replay,collect_fn,atomic_pickle,json_value
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.runner import metadata,save_json
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.two_box_data import prepare as prepare_two_box


def build_agent(env,config):
    settings=official.get_settings_disco()
    settings.learning_rate=config['learning_rate']
    if 'dense' in config:
        settings.net_settings.net_args.dense=tuple(config['dense'])
    agent=official.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(),agent_settings=settings,batch_axis_name=None)
    if config.get('encoder')=='scaled_impala':
        from disco_experiments.spatial_policy import spatial_network
        channels=tuple(config.get('channels',[8,12,12,8]))
        hidden=config.get('embedding_size',192);pixels=config.get('cell_pixels',2)
        agent._network=spatial_network(agent,channels=channels,hidden_size=hidden,cell_pixels=pixels)
        settings.net_settings.name='scaled_impala'
        del settings.net_settings.net_args['dense']
        settings.net_settings.net_args.channels=channels
        settings.net_settings.net_args.hidden_size=hidden
        settings.net_settings.net_args.cell_pixels=pixels
    if config.get('input_normalization_file'):
        from disco_experiments.input_normalization import load_statistics,condition_network
        mean,scale=load_statistics(config['input_normalization_file'],config['input_normalization_sha256'],
            env.single_observation_spec()['observation'].shape)
        agent._network=condition_network(agent._network,mean,scale)
    if config.get('weight_decay',0) or config.get('cosine_decay_updates'):
        # Extend only the optimiser profile. The Disco rule, output heads,
        # target update and Adam denominator remain upstream implementations.
        schedule=(optax.cosine_decay_schedule(settings.learning_rate,config['cosine_decay_updates'])
                  if config.get('cosine_decay_updates') else lambda _:settings.learning_rate)
        agent._optimizer=optax.chain(optimizers.scale_by_adam_sg_denom(),
            optax.clip(settings.max_abs_update),optax.add_decayed_weights(config.get('weight_decay',0)),
            optax.scale_by_schedule(lambda count:-schedule(count)))
    return agent


def replay_batch(replay,rollout,config):
    """Sample old trajectories before insertion; explicitly retain fresh data."""
    fresh=config.get('fresh_trajectories',0)
    if fresh:
        assert fresh==config['actor_streams'] and fresh<config['replay_batch']
        if replay.size<config['replay_batch']-fresh:
            replay.add(rollout)
            return None
        old=replay.sample(config['replay_batch']-fresh)
        # Compact replay retains only the historical outputs actually consumed.
        # Use the same structure for fresh entries; every current/target head
        # remains computed inside the original learner.
        fresh_rollout=rollout
        if config.get('compact_replay'):
            fresh_rollout=rollout.replace(agent_outs={'logits':rollout.agent_outs['logits']})
        batch=jax.tree.map(lambda a,b:np.concatenate([np.asarray(a),b],axis=1),fresh_rollout,old)
        replay.add(rollout)
        return batch
    replay.add(rollout)
    minimum=max(config['replay_batch'],config.get('replay_min_trajectories',0))
    return None if replay.size<minimum else replay.sample(config['replay_batch'])


def evaluation(boards,agent,frame_stack=1,num_boxes=4):
    env=make_env(boards,len(boards[0]),eval_mode=True,frame_stack=frame_stack,num_boxes=num_boxes)
    def evaluate(params,key,mode):
        key,ekey,akey=jax.random.split(key,3)
        es,ts=env.reset_ids(ekey,jnp.arange(env.batch_size))
        actor=agent.initial_actor_state(akey)
        def body(carry,key):
            es,ts,actor=carry
            action_ts,actor=agent.actor_step(params,key,ts,actor)
            actions=jnp.where(mode==1,jnp.argmax(action_ts.logits,axis=-1),action_ts.actions)
            actions=jnp.where(mode==2,jax.random.randint(jax.random.fold_in(key,111),(env.batch_size,),0,4),actions)
            es,ts=env.step(es,actions)
            return (es,ts,actor),None
        (es,_,_),_=jax.lax.scan(body,(es,ts,actor),jax.random.split(key,120))
        return dict(solved=es.solves,returns=es.return_sum,max_boxes=es.episode_max_boxes,
                    final_boxes=jax.vmap(env.boxes)(es.board),deadlocks=jax.vmap(env.corner_deadlock)(es.board))
    return jax.jit(evaluate)


def summarize(x):
    return dict(solve_rate=float(np.mean(x['solved'])),mean_return=float(np.mean(x['returns'])),
                mean_max_boxes=float(np.mean(x['max_boxes'])),mean_final_boxes=float(np.mean(x['final_boxes'])),
                static_corner_deadlock_rate=float(np.mean(x['deadlocks'])))


def validate_continuation(previous, current):
    """Only extend the budget; never silently change a resumed experiment."""
    mutable={'physical_steps','wall_limit_seconds'}
    assert {k:v for k,v in previous.items() if k not in mutable}=={k:v for k,v in current.items() if k not in mutable}, 'Training settings changed'
    assert current['physical_steps']>=previous['physical_steps'], 'Budget must not decrease'


def run(config,output,resume_from=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists() and json.loads((output/'result.json').read_text())['completed']:
        assert json.loads((output/'manifest.json').read_text())['config']==config,'Config mismatch'
        print('Already complete:',output,flush=True)
        return
    num_boxes=config.get('num_boxes',4)
    data,levels=(prepare_two_box('data/two_box',config['train_levels'],config['validation_levels']) if num_boxes==2
                 else prepare_data('data/boxoban',config['train_levels'],config['validation_levels']))
    if 'training_subset_indices' in config:
        indices=np.asarray(config['training_subset_indices'],np.int32)
        assert len(indices)>0 and len(np.unique(indices))==len(indices)
        assert np.all((indices>=0)&(indices<len(data['train'][0])))
        data=dict(data,train=tuple(x[indices] for x in data['train']))
    manifest=output/'manifest.json'
    parent=None
    if resume_from is not None:
        source=Path(resume_from).resolve()
        assert source!=output.resolve(), 'Use a separate output directory for a budget extension'
        old=json.loads((source/'manifest.json').read_text())
        validate_continuation(old['config'],config)
        with (source/'checkpoint.pkl').open('rb') as f:
            checkpoint_hash=hashlib.file_digest(f,'sha256').hexdigest()
        parent=dict(directory=str(source),checkpoint_sha256=checkpoint_hash,
            previous_config=old['config'],previous_result=json.loads((source/'result.json').read_text()))
    if manifest.exists():
        assert json.loads(manifest.read_text())['config']==config,'Config mismatch'
    else:
        save_json(manifest,dict(config=config,hardware=metadata(),datasets=levels,
            scope='One-seed development pilot, not a final method comparison',
            actual_training_levels=len(data['train'][0]),
            input_preprocessing=('Fixed training-only mean grid and channel variance normalization; binary replay unchanged' if config.get('input_normalization_file') else 'Raw binary semantic frames'),
            architecture=(f"Scaled IMPALA-family encoder {config.get('channels')}, FC{config.get('embedding_size')}; original action-LSTM128 and full Disco heads/rule" if config.get('encoder')=='scaled_impala' else f"Release MLP{config.get('dense',[512,512])}, action-LSTM128, all Disco heads/rule weights"),
            encoder_fidelity=('Explicit IMPALA-family adaptation; published Sokoban-specific encoder unverified' if config.get('encoder')=='scaled_impala' else 'Official released example MLP'),
            compute_change=f"{config['actor_streams']} actor streams, batch{config['replay_batch']}; nominal reuse{config['replay_batch']/config['actor_streams']:g}; fresh trajectories per batch: {config.get('fresh_trajectories',0)}",
            observation=f"10x10 wall/target/box/player channels, {config.get('frame_stack',1)} stacked frames; no level ID, step count, action mask or solver hints",
            optimizer_extension=dict(weight_decay=config.get('weight_decay',0),cosine_decay_updates=config.get('cosine_decay_updates'),weight_decay_mask='all agent parameters'),
            environment=f'Jumanji1.1.1 push mechanics, {num_boxes} boxes, dense reward and 120-step limit; explicit nonphysical reset transition',
            terminal_observation=('Reset observation at LAST, matching the released wrapper' if config.get('terminal_observation_reset') else 'Final physical observation at LAST'),
            task_scope=('User-approved two-box reverse-generated curriculum; not the official four-box benchmark' if num_boxes==2 else 'Four-box Boxoban'),
            continuation=parent))
        snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
        if config.get('input_normalization_file'):
            (snapshot/'input_statistics.npz').write_bytes(Path(config['input_normalization_file']).read_bytes())
        for path in Path(__file__).parent.glob('*.py'):
            (snapshot/path.name).write_bytes(path.read_bytes())
    env=make_env(data['train'],config['actor_streams'],frame_stack=config.get('frame_stack',1),num_boxes=num_boxes,
        terminal_observation_reset=config.get('terminal_observation_reset',False))
    agent=build_agent(env,config)
    save_json(output/'agent_settings.json',json.loads(json.dumps(agent.settings.to_dict(),default=json_value)))
    eta=load_disco103()
    expected,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(expected)==jax.tree.structure(eta)
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)):
        assert a.shape==b.shape and a.dtype==b.dtype
    collect=collect_fn(env,agent,config['training_transitions'])
    def update(learner,batch,actor,key):
        learner,_,logs=agent.learner_step(rng=key,rollout=batch,learner_state=learner,
            agent_net_state=actor,update_rule_params=eta,is_meta_training=False)
        return learner,{k:logs[k] for k in ['total_loss','global_gradient_norm','global_update_norm','entropy','q_loss','pi_loss','agent_q_mean','pi_hat_entropy']}
    learn=jax.jit(update)
    val=evaluation(data['valid'],agent,config.get('frame_stack',1),num_boxes)
    repeats=config.get('train_eval_repeats',1)
    train_boards=tuple(np.repeat(x,repeats,axis=0) for x in data['train'])
    train_eval=evaluation(train_boards,agent,config.get('frame_stack',1),num_boxes)
    start=time.perf_counter();prior=0.
    lkey,akey,ekey,key=jax.random.split(jax.random.PRNGKey(config['seed']),4)
    learner=jax.jit(agent.initial_learner_state)(lkey)
    initial=jax.device_get(learner.params)
    actor=agent.initial_actor_state(akey);es,ts=jax.jit(env.reset)(ekey)
    replay_type=CompactReplay if config.get('compact_replay') else Replay
    replay=replay_type(config['replay_capacity'],17000+config['seed'])
    checkpoint=output/'checkpoint.pkl'
    history=[];updates=processed=0
    quality_stop_reason=None
    baseline=None
    restore=checkpoint if checkpoint.exists() else Path(resume_from)/'checkpoint.pkl' if resume_from else None
    if restore is not None:
        with restore.open('rb') as f: p=pickle.load(f)
        if restore==checkpoint: assert p['config']==config
        else: validate_continuation(p['config'],config)
        learner,actor,es,ts,key=jax.device_put(p['state'])
        replay=p['replay'];history=p['history'];updates=p['updates'];processed=p['processed']
        prior=p['elapsed'];baseline=p['baseline']
        print(f'Restored exact learner/optimizer/meta-memory/replay/environment/RNG at {int(es.steps.sum())} steps',flush=True)
    eval_key=jax.random.PRNGKey(88000+config['seed'])
    if baseline is None:
        random=jax.device_get(val(learner.params,eval_key,2))
        untrained=jax.device_get(val(learner.params,eval_key,0))
        baseline=dict(random=summarize(random),untrained=summarize(untrained))
        np.savez_compressed(output/'baseline_evaluation.npz',**{'random_'+k:v for k,v in random.items()},
                            **{'untrained_'+k:v for k,v in untrained.items()})
        save_json(output/'baseline.json',baseline)
    training_baseline=None
    if config.get('train_sampled_evaluation'):
        training_baseline_path=output/'training_baseline.json'
        if training_baseline_path.exists():
            training_baseline=json.loads(training_baseline_path.read_text())
        else:
            training_baseline={label:summarize(jax.device_get(train_eval(initial,jax.random.fold_in(eval_key,2),mode)))
                               for label,mode in [('random',2),('untrained',0)]}
            save_json(training_baseline_path,training_baseline)
    print('Baseline:',json.dumps(baseline),flush=True)
    next_eval=(int(es.steps.sum())//config['evaluate_every_steps']+1)*config['evaluate_every_steps']
    last_log=last_save=time.perf_counter()
    while int(es.steps.sum())<config['physical_steps'] and time.perf_counter()-start<config['wall_limit_seconds']:
        key,ckey,lkey=jax.random.split(key,3)
        actor,es,ts,rollout,_,_=collect(learner.params,actor,es,ts,ckey)
        batch=replay_batch(replay,rollout,config)
        if batch is None: continue
        learner,metrics=learn(learner,batch,actor,lkey)
        metrics={k:float(v) for k,v in jax.device_get(metrics).items()}
        if not all(np.isfinite(v) for v in metrics.values()): raise FloatingPointError(metrics)
        updates+=1;processed+=int(np.asarray(batch.discounts[:-1]).sum())
        steps=int(es.steps.sum())
        if steps>=next_eval:
            records={}
            arrays={}
            for label,mode in [('sampled',0),('greedy',1)]:
                stats=jax.device_get(val(learner.params,eval_key,mode))
                records[label]=summarize(stats)
                arrays.update({label+'_'+k:v for k,v in stats.items()})
            tr=jax.device_get(train_eval(learner.params,jax.random.fold_in(eval_key,1),1))
            records['train_greedy']=summarize(tr)
            if config.get('train_sampled_evaluation'):
                sampled_train=jax.device_get(train_eval(learner.params,jax.random.fold_in(eval_key,2),0))
                records['train_sampled']=summarize(sampled_train)
            frames=np.asarray(rollout.observations['observation'])
            valid=np.asarray(rollout.discounts[:-1],bool)
            unchanged=np.all(frames[1:,...,-2:]==frames[:-1,...,-2:],axis=(2,3,4))
            metrics['recent_no_board_change_fraction']=float(unchanged[valid].mean()) if valid.any() else 0.
            row=dict(physical_steps=steps,updates=updates,elapsed_seconds=prior+time.perf_counter()-start,
                validation=records,online_solve_rate=float(es.solves.sum()/jnp.maximum(es.episodes.sum(),1)),
                rss_mib=psutil.Process().memory_info().rss/2**20,**metrics)
            history.append(row)
            np.savez_compressed(output/f'eval_{steps}.npz',**arrays)
            save_json(output/'progress.json',dict(baseline=baseline,history=history))
            print(f"steps={steps} updates={updates} val_solved={records['sampled']['solve_rate']:.3f} max_boxes={records['sampled']['mean_max_boxes']:.2f} train_solved={records['train_greedy']['solve_rate']:.3f} seconds={row['elapsed_seconds']:.0f}",flush=True)
            next_eval+=config['evaluate_every_steps'];last_log=time.perf_counter()
            guard=config.get('collapse_guard')
            if guard and len(history)>=guard['consecutive_evaluations']:
                recent=history[-guard['consecutive_evaluations']:]
                if all(r['entropy']<guard['entropy_below'] and
                       r['recent_no_board_change_fraction']>guard['blocked_above'] and
                       r['validation'].get('train_sampled',r['validation']['train_greedy'])['solve_rate']==0 and
                       (training_baseline is None or
                        r['validation']['train_sampled']['mean_return']<=max(b['mean_return'] for b in training_baseline.values()))
                       for r in recent):
                    quality_stop_reason='Collapsed policy without training solves; stop for diagnosis'
                    print(quality_stop_reason,flush=True)
                    break
        elif time.perf_counter()-last_log>25:
            print(f'steps={steps}/{config["physical_steps"]} updates={updates} seconds={prior+time.perf_counter()-start:.0f}',flush=True)
            last_log=time.perf_counter()
        if time.perf_counter()-last_save>120:
            atomic_pickle(checkpoint,dict(config=config,state=jax.device_get((learner,actor,es,ts,key)),
                replay=replay,history=history,updates=updates,processed=processed,
                elapsed=prior+time.perf_counter()-start,baseline=baseline))
            last_save=time.perf_counter()
    # Always retain resumable replay/state, including at budget completion.
    elapsed=prior+time.perf_counter()-start
    atomic_pickle(checkpoint,dict(config=config,state=jax.device_get((learner,actor,es,ts,key)),
        replay=replay,history=history,updates=updates,processed=processed,elapsed=elapsed,baseline=baseline))
    host=jax.device_get(learner)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(host))
    assert weight_sha256()==json.loads(manifest.read_text())['hardware']['disco103_sha256']
    atomic_pickle(output/'policy.pkl',dict(config=config,learner=host))
    result=dict(completed=int(es.steps.sum())>=config['physical_steps'],physical_steps=int(es.steps.sum()),
        updates=updates,wall_seconds=elapsed,baseline=baseline,training_baseline=training_baseline,history=history,quality_stop_reason=quality_stop_reason,
        parameter_count=sum(x.size for x in jax.tree.leaves(host.params)),
        parameter_change_l2=float(np.sqrt(sum(np.square(a-b).sum() for a,b in zip(jax.tree.leaves(initial),jax.tree.leaves(host.params))))),
        realized_reuse=processed/int(es.steps.sum()),rss_mib=psutil.Process().memory_info().rss/2**20)
    if config.get('compact_replay'):
        result['replay_storage']=dict(capacity_trajectories=replay.capacity,stored_trajectories=replay.size,
            allocated_bytes=replay.allocated_bytes,occupied_bytes=replay.occupied_bytes,
            lossless_binary_observations=True,behaviour_outputs_stored=['logits'])
    save_json(output/'result.json',result)
    print('Finished:',json.dumps({k:v for k,v in result.items() if k not in ['history','baseline']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/sokoban.json');p.add_argument('--output',default='results/sokoban')
    p.add_argument('--resume-from',help='Fork an existing checkpoint while only extending its budget')
    args=p.parse_args();run(json.loads(Path(args.config).read_text()),args.output,args.resume_from)

if __name__=='__main__': main()
