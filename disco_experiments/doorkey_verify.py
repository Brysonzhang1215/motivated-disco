"""Runpod-only native MiniGrid parity checks and saved-policy verification."""
import argparse
from collections import deque
import hashlib
import inspect
import json
import pickle
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import minigrid
import numpy as np
from minigrid.core.grid import Grid
from minigrid.core.world_object import Door, Goal, Key
from minigrid.wrappers import FullyObsWrapper

from disco_experiments.doorkey_env import DoorKey, STARTS, MAX_STEPS, ENV_ID, raw_image, observation
from disco_experiments.doorkey_train import (build, digest, evaluator, evaluate_banks,
                                           save_json, source_hashes)


def native_env():
    if ENV_ID not in gym.envs.registry:
        minigrid.register_minigrid_envs()
    return FullyObsWrapper(gym.make(ENV_ID))


def set_native(env, s):
    e=env.unwrapped
    e.grid=Grid(5,5);e.grid.wall_rect(0,0,5,5);e.grid.vert_wall(2,0)
    e.put_obj(Goal(),3,3)
    e.put_obj(Door('yellow',is_open=int(s.door_state)==0,is_locked=int(s.door_state)==2),2,int(s.door_y))
    e.agent_pos=tuple(map(int,s.pos));e.agent_dir=int(s.direction)
    e.step_count=int(s.t)
    e.carrying=None
    if int(s.key_pos[0])<0:
        e.carrying=Key('yellow');e.carrying.cur_pos=np.array([-1,-1])
    else:
        e.put_obj(Key('yellow'),*map(int,s.key_pos))


def native_signature(env):
    e=env.unwrapped
    doors=[(i%5,i//5,x) for i,x in enumerate(e.grid.grid) if x is not None and x.type=='door']
    keys=[(i%5,i//5) for i,x in enumerate(e.grid.grid) if x is not None and x.type=='key']
    assert len(doors)==1 and (len(keys)==1 or e.carrying is not None)
    x,y,door=doors[0];assert x==2
    status=0 if door.is_open else 2 if door.is_locked else 1
    return tuple(map(int,e.agent_pos))+(int(e.agent_dir),)+tuple(keys[0] if keys else (-1,-1))+(y,status)


def state_signature(s):
    return tuple(map(int,s.pos))+(int(s.direction),)+tuple(map(int,s.key_pos))+(int(s.door_y),int(s.door_state))


def from_signature(env, sig, t=0):
    px,py,d,kx,ky,dy,ds=sig
    s=env.initial(jax.random.PRNGKey(0),0)
    return s._replace(pos=jnp.array([px,py],jnp.int32),direction=jnp.int32(d),
        key_pos=jnp.array([kx,ky],jnp.int32),door_y=jnp.int32(dy),door_state=jnp.int32(ds),t=jnp.int32(t))


def check_environment(output):
    assert minigrid.__version__=='2.3.1',minigrid.__version__
    env=native_env();env.reset(seed=0)
    assert env.unwrapped.max_steps==MAX_STEPS and env.action_space.n==7
    adapter=DoorKey(1)
    # Every legal configuration of positions/inventory/door/heading, all actions,
    # at the first step and the exact timeout boundary, against Farama itself.
    floor=[(1,y) for y in (1,2,3)]+[(3,1),(3,2)]
    before=[];actions=[];expected=[];obs_expected=[];rewards=[];ends=[]
    for dy in (1,2):
        for ds in (0,1,2):
            positions=floor+([(2,dy)] if ds==0 else [])
            for pos in positions:
                for key in [(-1,-1)]+[k for k in floor if k!=pos]:
                    for direction in range(4):
                        for t in (0,249):
                            s=from_signature(adapter,pos+(direction,)+key+(dy,ds),t)
                            for action in range(7):
                                set_native(env,s)
                                obs,r,terminated,truncated,_=env.step(action)
                                before.append(s);actions.append(action)
                                expected.append(native_signature(env));obs_expected.append(obs['image'])
                                rewards.append(r);ends.append(terminated or truncated)
    batch=jax.tree.map(lambda *x:jnp.stack(x),*before)
    after,ts=jax.jit(jax.vmap(adapter.move))(batch,jnp.asarray(actions,jnp.int32))
    got=jax.device_get(after)
    actual=np.concatenate([got.pos,got.direction[:,None],got.key_pos,
                           got.door_y[:,None],got.door_state[:,None]],axis=1)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(np.asarray(jax.jit(jax.vmap(raw_image))(after)),obs_expected)
    np.testing.assert_allclose(np.asarray(ts.reward),rewards,atol=1e-7,rtol=0)
    np.testing.assert_array_equal(np.asarray(after.last),ends)
    np.testing.assert_array_equal(np.asarray(ts.step_type),np.where(ends,2,1))
    np.testing.assert_array_equal(np.asarray(after.steps),np.ones(len(before)))
    # Check the full native reset support, not merely a few example boards.
    starts=set()
    for seed in range(4096):
        env.reset(seed=seed)
        px,py,d,kx,ky,dy,ds=native_signature(env)
        assert px==kx==1 and ds==2
        starts.add((dy,py,ky,d))
    assert starts==set(map(tuple,STARTS.tolist())) and len(starts)==48
    # Check reset slots and absorbing evaluation lanes separately from dynamics.
    s=adapter.initial(jax.random.PRNGKey(12),0)._replace(t=jnp.int32(249))
    terminal,_=jax.jit(adapter._step)(s,jnp.int32(6))
    new,ts=jax.jit(adapter._step)(terminal,jnp.int32(2))
    assert int(new.steps)==1 and int(new.episodes)==1 and int(new.t)==0
    assert int(ts.step_type)==0 and float(ts.reward)==0 and not bool(new.last)
    ev=DoorKey(1,True);again,ts=jax.jit(ev._step)(terminal,jnp.int32(2))
    assert state_signature(again)==state_signature(terminal) and int(again.steps)==1 and int(ts.step_type)==2
    report=dict(passed=True,minigrid_version=minigrid.__version__,gymnasium_version=gym.__version__,
        transition_cases=len(before),native_initial_configs=len(starts),native_reset_seeds_checked=4096,
        checks=['all seven actions','key pickup/drop','locked/closed/open door','goal reward',
                'timeout boundary','fully observable image parity','physical counters','reset and absorbing lanes'],
        native_sources={inspect.getfile(type(env.unwrapped)):hashlib.sha256(inspect.getsource(type(env.unwrapped)).encode()).hexdigest()})
    save_json(output/'environment_verification.json',report)
    env.close()
    print('ENVIRONMENT_VERIFIED',json.dumps(report),flush=True)


def native_policy_check(agent, params, config):
    """Same policy action stream in native Gym and adapter on all 48 starts."""
    adapter=DoorKey(len(STARTS),True)
    act=jax.jit(agent.actor_step)
    games=[native_env() for _ in STARTS]
    key=jax.random.fold_in(jax.random.PRNGKey(274400),0)
    key,ekey,akey=jax.random.split(key,3)
    es,ts=jax.jit(adapter.reset_ids)(ekey,jnp.arange(len(STARTS)))
    host=jax.device_get(es)
    for i,g in enumerate(games):
        g.reset(seed=0);set_native(g,jax.tree.map(lambda x:x[i],host))
    ended=np.zeros(len(games),bool);scores=np.zeros(len(games));lengths=np.zeros(len(games),int)
    actor=agent.initial_actor_state(akey)
    for k in jax.random.split(key,MAX_STEPS):
        ka,_=jax.random.split(k)
        ats,actor=act(params,ka,ts,actor)
        actions=np.asarray(ats.actions)
        next_images=[]
        for i,(g,a) in enumerate(zip(games,actions,strict=True)):
            if not ended[i]:
                obs,r,term,trunc,_=g.step(int(a));scores[i]+=r;lengths[i]+=1
                ended[i]=term or trunc
                next_images.append((i,obs['image']))
        es,ts=jax.jit(adapter.step)(es,jnp.asarray(actions))
        images=np.asarray(jax.jit(jax.vmap(raw_image))(es))
        for i,im in next_images:
            np.testing.assert_array_equal(images[i],im)
    assert ended.all()
    np.testing.assert_allclose(np.asarray(es.returns),scores,atol=1e-7,rtol=0)
    np.testing.assert_array_equal(np.asarray(es.t),lengths)
    for g in games:g.close()
    return dict(episodes=len(games),solves=int((scores>0).sum()),
                mean_return=float(scores.mean()),all_native_trajectories_match=True)


def verify_final(output):
    config=json.loads((output/'config.json').read_text())
    result=json.loads((output/'result.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['source_hashes']==source_hashes()
    assert result['physical_steps']==config['training_steps'] and result['outer_updates']==0
    assert digest(output/'policy.pkl')==result['policy_sha256']
    assert digest(output/'checkpoint.pkl')==result['checkpoint_sha256']
    with (output/'checkpoint.pkl').open('rb') as f: checkpoint=pickle.load(f)
    with (output/'policy.pkl').open('rb') as f: params=pickle.load(f)
    learner,_,es,_,_=checkpoint['state']
    for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(learner.params),strict=True):
        np.testing.assert_array_equal(a,b)
    assert int(np.asarray(es.steps).sum())==config['training_steps']
    assert checkpoint['updates']==result['updates']
    _,agent=build(config)
    score=evaluator(agent)
    controls=json.loads((output/'controls.json').read_text())
    reproduced=dict(sampled=evaluate_banks(score,params,config['evaluation_banks']),
        greedy=evaluate_banks(score,params,1,greedy=True),
        untrained=evaluate_banks(score,checkpoint['initial'],config['evaluation_banks']),
        random=evaluate_banks(score,checkpoint['initial'],config['evaluation_banks'],True))
    assert reproduced['sampled']==result['sampled'] and reproduced['greedy']==result['greedy']
    assert reproduced['untrained']==controls['untrained'] and reproduced['random']==controls['random']
    native=native_policy_check(agent,jax.device_put(params),config)
    assert native['solves']==sum(result['sampled']['banks'][0]['solves'])
    proof=dict(passed=True,physical_steps=result['physical_steps'],updates=result['updates'],
        rule_sha256=result['rule_sha256'],policy_sha256=result['policy_sha256'],
        checkpoint_sha256=result['checkpoint_sha256'],native_policy_check=native,
        reproduced_evaluation_banks=True,seed=config['seed'],device=jax.devices()[0].device_kind)
    save_json(output/'verification.json',proof)
    render_report(output,config,result,controls)
    print('FINAL_VERIFIED',json.dumps(proof),flush=True)


def render_report(output,config,result,controls):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=json.loads((output/'progress.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    xs=[r['physical_steps']/1e6 for r in history]
    axes[0].plot(xs,[100*r['evaluation']['success_rate'] for r in history],marker='o')
    axes[0].set(ylabel='Solved episodes (%)',ylim=(0,101),title='Sampled policy · 192 episodes per checkpoint')
    axes[1].plot(xs,[r['evaluation']['mean_return'] for r in history],marker='o')
    axes[1].set(ylabel='Mean native return',ylim=(0,1),title='Native reward rewards faster solutions')
    for ax in axes:ax.set_xlabel('Physical training moves (millions)');ax.grid(alpha=.2)
    fig.suptitle('Original Disco103 · MiniGrid DoorKey 5×5 · seed 0')
    fig.tight_layout();fig.savefig(output/'learning_curves.png',dpi=160);plt.close(fig)
    rows=[]
    for name,r in [('Uniform random',controls['random']),('Untrained seed 0',controls['untrained']),
                   ('Disco103 at 20M',result['sampled'])]:
        rows.append(f"| {name} | {r['solves']}/{r['episodes']} ({r['success_rate']:.2%}) | {r['mean_return']:.4f} | {r['mean_length']:.1f} |")
    text=f'''# Original Disco103 on MiniGrid DoorKey 5×5

Seed 0 trained from scratch for exactly {result['physical_steps']:,} physical actions and {result['updates']:,} agent updates on Runpod. The released Disco103 weights remained frozen; there were zero outer updates and no learned intrinsic rewards.

| Policy | Success | Mean native return | Mean episode length |
|---|---:|---:|---:|
{chr(10).join(rows)}

Final greedy policy: {result['greedy']['solves']}/{result['greedy']['episodes']} ({result['greedy']['success_rate']:.2%}). The primary result is the sampled policy, evaluated with 32 action-sampling banks across all 48 possible native starting configurations (1,536 episodes). These are evaluations on the same task distribution; they are not unseen-layout generalization. One training seed is used.

![Learning curves](learning_curves.png)

MiniGrid {config['minigrid_version']}, `{config['env_id']}`, all seven native actions, native 250-step limit, reward `1 - 0.9 * episode_steps / 250` on success and zero otherwise. Observations are a lossless one-hot encoding of the fully observable 5×5 grid, including agent orientation. The constant mission is omitted. This differs from MiniGrid's default partial observation. There is no reward shaping, action mask, oracle training, curriculum or changed dynamics.

The original released MLP512×512/action-LSTM128 architecture, heads, optimizer and default learning rate 0.0003 are retained. Two actor streams collect 28 transitions each; uniform FIFO replay holds 1,024 trajectories and samples batches of 64. One learner update follows each collection after warm-up. Explicit reset slots and all evaluation interactions are excluded from the training budget. The final {result['tail_moves']} moves form a partial collection that is counted but not inserted into replay.

The GPU adapter was checked against native Farama MiniGrid for all actions, legal object/door states and timeout boundaries. Native MiniGrid resets cover the same complete 48-configuration support. Saved policy and full checkpoint were reloaded and all final, initial and random evaluation banks reproduced. A native MiniGrid execution of the trained policy reproduced a complete 48-episode action bank. [Environment verification](environment_verification.json) · [Final verification](verification.json) · [Exact settings and source hashes](manifest.json).
'''
    if (output/'restart_note.json').exists():
        text += '\nAn earlier execution of seed 0 stalled after its last logged 500,000 moves, before a full checkpoint was saved. Its logs were preserved and the same seed was restarted from scratch with GPU command buffers disabled and checkpoints after each evaluation. The 20M total describes the retained agent; discarded work from that first attempt is additional. [Restart record](restart_note.json).\n'
    (output/'REPORT.md').write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--environment-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if jax.devices()[0].platform!='gpu':
        raise RuntimeError('Verification must run on Runpod GPU')
    if a.environment_only:check_environment(a.output)
    else:verify_final(a.output)


if __name__=='__main__':
    main()
