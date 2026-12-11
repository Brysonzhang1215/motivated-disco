"""Bounded CPU feasibility check, not a learning experiment or benchmark score."""
import argparse
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.release_train import collect_fn
from disco_experiments.runner import save_json
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.sokoban_train import build_agent
from disco_experiments.spatial_policy import spatial_network


def profile(output,width_divisor=16,repeats=5,actor_streams=None):
    config=json.loads(Path('configs/sokoban_calibrated.json').read_text())
    if actor_streams is not None: config['actor_streams']=actor_streams
    data,_=prepare_data('data/boxoban',config['train_levels'],config['validation_levels'])
    env=make_env(data['train'],config['actor_streams'],frame_stack=config['frame_stack'])
    channels=tuple(x//width_divisor for x in (256,384,384,256))
    agent=build_agent(env,config)
    agent._network=spatial_network(agent,channels=channels,hidden_size=192,cell_pixels=2)
    eta=load_disco103();original_sha=weight_sha256()
    print(f'Profiling four-group IMPALA encoder {channels}, FC192, original action-LSTM128 and all Disco heads',flush=True)
    started=time.perf_counter()
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(100))
    actor=agent.initial_actor_state(jax.random.PRNGKey(101))
    state,ts=env.reset(jax.random.PRNGKey(102))
    collect=collect_fn(env,agent,config['training_transitions'])
    actor,state,ts,rollout,_,_=collect(learner.params,actor,state,ts,jax.random.PRNGKey(103))
    jax.block_until_ready((learner,rollout))
    shapes={k:list(v.shape[2:]) for k,v in rollout.agent_outs.items()}
    # Repeated data is solely for timing a real full-size learner update.
    # It is not counted as new interaction or evidence of solving Sokoban.
    thin=rollout.replace(agent_outs={'logits':rollout.logits})
    batch_indices=jnp.arange(config['replay_batch'])%config['actor_streams']
    batch=jax.tree.map(lambda x:jnp.take(x,batch_indices,axis=1),thin)
    @jax.jit
    def learn(learner,batch,key):
        learner,_,logs=agent.learner_step(rng=key,rollout=batch,learner_state=learner,
            agent_net_state=actor,update_rule_params=eta,is_meta_training=False)
        return learner,jnp.array([logs['total_loss'],logs['global_gradient_norm']])
    learner,metrics=learn(learner,batch,jax.random.PRNGKey(104))
    jax.block_until_ready((learner,metrics))
    compile_seconds=time.perf_counter()-started
    started=time.perf_counter()
    for i in range(repeats): learner,metrics=learn(learner,batch,jax.random.PRNGKey(200+i))
    jax.block_until_ready((learner,metrics))
    learner_seconds=(time.perf_counter()-started)/repeats
    started=time.perf_counter();before=int(state.steps.sum())
    for i in range(repeats):
        actor,state,ts,_,_,_=collect(learner.params,actor,state,ts,jax.random.PRNGKey(300+i))
    jax.block_until_ready(state)
    collection_seconds=(time.perf_counter()-started)/repeats
    physical_per_collection=(int(state.steps.sum())-before)/repeats
    assert original_sha==weight_sha256()
    assert np.isfinite(np.asarray(metrics)).all()
    rate=physical_per_collection/(learner_seconds+collection_seconds)
    record=dict(scope='CPU feasibility only; repeated batch; no claim of learning or solves',
        encoder='Four IMPALA-family residual groups, two residual blocks per group; symbolic cells expanded2x',
        published_sokoban_backbone_fidelity='Unverified; explicit encoder adaptation',channels=channels,
        hidden_size=192,action_model_lstm_size=128,output_shapes=shapes,rule_sha256=original_sha,
        parameter_count=sum(x.size for x in jax.tree.leaves(learner.params)),
        batch_size=config['replay_batch'],trajectory_observations=config['training_transitions']+1,
        actor_streams=config['actor_streams'],nominal_reuse=config['replay_batch']/config['actor_streams'],
        compile_and_init_seconds=compile_seconds,learner_seconds_per_update=learner_seconds,
        collection_seconds_per_update=collection_seconds,estimated_physical_steps_per_second=rate,
        estimated_5m_training_hours=5000000/rate/3600,
        caveats=['Other original-protocol training was live during this measurement',
                 'Estimate excludes replay conversion, evaluation, checkpointing, and startup',
                 'Do not compare timing directly with an isolated run'])
    save_json(output,record);print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/spatial_profile.json')
    parser.add_argument('--width-divisor',type=int,choices=[16,32],default=16)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--actor-streams',type=int,choices=[8,16,32],default=8)
    args=parser.parse_args();profile(args.output,args.width_divisor,args.repeats,args.actor_streams)
