"""Record a genuine solved validation episode from an existing Disco policy.

Reproduce the full fixed evaluation batch and RNG before selecting the first
successful level. The GIF is illustrative; all-level scores and raw trajectories
are retained. No demonstration is created when the policy solves no levels.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.runner import save_json
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.sokoban_train import build_agent,summarize
from disco_experiments.two_box_data import prepare as prepare_two_box


def trajectory_recorder(env,agent):
    @jax.jit
    def record(params,key,greedy):
        key,ekey,akey=jax.random.split(key,3)
        state,ts=env.reset_ids(ekey,jnp.arange(env.batch_size))
        initial=state.board.variable_grid
        actor=agent.initial_actor_state(akey)
        def step(carry,rng):
            state,ts,actor=carry
            ats,actor=agent.actor_step(params,rng,ts,actor)
            actions=jnp.where(greedy,jnp.argmax(ats.logits,-1),ats.actions)
            state,ts=env.step(state,actions)
            trace=dict(variable_grid=state.board.variable_grid,actions=actions,
                       rewards=ts.reward,last=state.last)
            return (state,ts,actor),trace
        (state,_,_),trace=jax.lax.scan(step,(state,ts,actor),jax.random.split(key,120))
        score=dict(solved=state.solves,returns=state.return_sum,max_boxes=state.episode_max_boxes,
            final_boxes=jax.vmap(env.boxes)(state.board),deadlocks=jax.vmap(env.corner_deadlock)(state.board))
        return initial,trace,score
    return record


def render(fixed,grids,rewards,actions,label,solved_count,total,path,split_label="Held-out evaluation"):
    from PIL import Image,ImageDraw,ImageFont
    tile=32;margin=20;top=60
    font=ImageFont.load_default(size=14)
    frames=[]
    num_boxes=int((fixed==2).sum())
    for step,grid in enumerate(grids):
        im=Image.new('RGB',(360,430),'#ffffff');draw=ImageDraw.Draw(im)
        draw.text((margin,10),label,fill='#17212b',font=font)
        boxes=int(((fixed==2)&(grid==4)).sum())
        draw.text((margin,32),f'Step {step} | boxes on targets: {boxes}/{num_boxes}',fill='#354453',font=font)
        for r in range(10):
            for c in range(10):
                x=margin+c*tile;y=top+r*tile
                wall=fixed[r,c]==1;target=fixed[r,c]==2
                draw.rectangle((x,y,x+tile-1,y+tile-1),fill='#454953' if wall else '#f4efdf',outline='#e4dece')
                if target: draw.ellipse((x+11,y+11,x+21,y+21),fill='#80a95e')
                if grid[r,c]==4:
                    draw.rectangle((x+4,y+4,x+27,y+27),fill='#719d55' if target else '#d59c40',outline='#79561f',width=2)
                    draw.line((x+7,y+7,x+24,y+24),fill='#79561f',width=2)
                    draw.line((x+24,y+7,x+7,y+24),fill='#79561f',width=2)
                elif grid[r,c]==3:
                    draw.ellipse((x+7,y+7,x+25,y+25),fill='#397ec0',outline='white',width=2)
        action='start' if step==0 else ['up','right','down','left'][int(actions[step-1])]
        reward=0 if step==0 else float(rewards[step-1])
        draw.text((margin,386),f'{action} | reward {reward:.1f}',fill='#354453',font=font)
        draw.text((margin,407),f'{split_label}: {solved_count}/{total} solved',fill='#17212b',font=font)
        frames.append(im)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=[500]+[100]*(len(frames)-2)+[1400],loop=0)


def record(directory,mode='sampled'):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text());config=manifest['config']
    result=json.loads((directory/'result.json').read_text())
    if not result['completed']: raise ValueError('Wait for the fixed-budget experiment to finish')
    num_boxes=config.get('num_boxes',4)
    data,_=(prepare_two_box('data/two_box',config['train_levels'],config['validation_levels']) if num_boxes==2 else
            prepare_data('data/boxoban',config['train_levels'],config['validation_levels']))
    env=make_env(data['valid'],config['validation_levels'],eval_mode=True,frame_stack=config.get('frame_stack',1),num_boxes=num_boxes)
    agent=build_agent(env,config)
    with (directory/'policy.pkl').open('rb') as file: learner=pickle.load(file)['learner']
    initial,trace,score=jax.device_get(trajectory_recorder(env,agent)(learner.params,
        jax.random.PRNGKey(88000+config['seed']),mode=='greedy'))
    expected_path=directory/f"eval_{result['history'][-1]['physical_steps']}.npz"
    with np.load(expected_path) as expected:
        for key,value in score.items():
            np.testing.assert_allclose(value,expected[f'{mode}_{key}'],atol=1e-6,rtol=1e-6)
    solved=np.flatnonzero(score['solved'])
    if not len(solved): raise ValueError('No solved levels; no success demonstration can be recorded')
    index=int(solved[0]);end=int(np.flatnonzero(trace['last'][:,index])[0])+1
    grids=np.concatenate([initial[index:index+1],trace['variable_grid'][:end,index]],0)
    fixed=data['valid'][0][index]
    assert int(((fixed==2)&(grids[-1]==4)).sum())==num_boxes
    output=directory/'demonstration';output.mkdir(exist_ok=True)
    np.savez_compressed(output/'evaluation_trajectories.npz',initial=initial,fixed_grid=data['valid'][0],
        **trace,**{'score_'+k:v for k,v in score.items()})
    render(fixed,grids,trace['rewards'][:end,index],trace['actions'][:end,index],
        f"Disco103 | seed{config['seed']} | {mode}",len(solved),env.batch_size,output/'solved_episode.gif')
    with (directory/'policy.pkl').open('rb') as file: checkpoint_hash=hashlib.file_digest(file,'sha256').hexdigest()
    save_json(output/'provenance.json',dict(seed=config['seed'],mode=mode,
        policy_sha256=checkpoint_hash,selection='First solved level in the fixed validation evaluation; illustrative only',
        validation_index=index,boxoban_level_id=(manifest['datasets']['splits']['valid']['source_level_ids'][index] if num_boxes==2 else manifest['datasets']['valid']['level_ids'][index]),
        episode_steps=end,evaluation=summarize(score),matches_saved_evaluation=True))
    print(output/'solved_episode.gif',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory');parser.add_argument('--mode',choices=['sampled','greedy'],default='sampled')
    args=parser.parse_args();record(args.directory,args.mode)
