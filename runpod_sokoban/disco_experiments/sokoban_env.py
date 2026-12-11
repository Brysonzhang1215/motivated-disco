"""Official Jumanji Sokoban dynamics with a Disco timestep adapter."""
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from dm_env import specs
from disco_rl import types
from jumanji.environments.routing.sokoban.env import Sokoban
from jumanji.environments.routing.sokoban.generator import Generator
from jumanji.environments.routing.sokoban.types import State as BoardState
from jumanji.environments.routing.sokoban.reward import DenseReward


class BoxCountReward(DenseReward):
    def __init__(self,num_boxes): self.num_boxes=num_boxes

    def __call__(self,state,action,next_state):
        before=self.count_targets(state);after=self.count_targets(next_state)
        return after-before+10.*(after==self.num_boxes)-.1


class BoxCountSokoban(Sokoban):
    """Native push mechanics with an explicit task box count."""
    def __init__(self,*,num_boxes,**kwargs):
        self.num_boxes=num_boxes
        super().__init__(reward_fn=BoxCountReward(num_boxes),**kwargs)

    def level_complete(self,state):
        return self.reward_fn.count_targets(state)==self.num_boxes

    def _get_extras(self,state):
        count=self.reward_fn.count_targets(state)
        return dict(prop_correct_boxes=count/self.num_boxes,solved=count==self.num_boxes)


class Levels(Generator):
    def __init__(self, fixed, variable):
        self.fixed=jnp.asarray(fixed,jnp.uint8)
        self.variable=jnp.asarray(variable,jnp.uint8)

    def at(self,key,index):
        variable=self.variable[index]
        pos=jnp.array(jnp.unravel_index(jnp.argmax(variable==3),(10,10)),jnp.int32)
        return BoardState(key=key,fixed_grid=self.fixed[index],variable_grid=variable,
                          agent_location=pos,step_count=jnp.array(0,jnp.int32))

    def __call__(self,key):
        key,ikey=jax.random.split(key)
        return self.at(key,jax.random.randint(ikey,(),0,len(self.fixed)))


def parse_file(path):
    mapping={'#':(1,0),'.':(2,0),'@':(0,3),'$':(0,4),' ':(0,0),'*':(2,4),'+':(2,3)}
    boards=[]; rows=[]; number=None
    def append():
        if not rows: return
        assert len(rows)==10 and all(len(row)==10 for row in rows)
        a=np.array([[mapping[c] for c in row] for row in rows],np.uint8)
        assert (a[...,1]==3).sum()==1 and (a[...,1]==4).sum()==4 and (a[...,0]==2).sum()==4
        boards.append((number,a[...,0],a[...,1]))
    for line in Path(path).read_text().splitlines():
        if line.startswith(';'):
            append();rows=[];number=int(line[1:].strip())
        elif line.startswith('#'): rows.append(line)
    append()
    return boards


def prepare_data(directory,train_count=256,valid_count=128):
    directory=Path(directory)
    selected={};seen=set();manifest={}
    for split,count,seed in [('train',train_count,2026),('valid',valid_count,2027)]:
        path=directory/f'{split}_000.txt'
        records=parse_file(path)
        chosen=[];ids=[]
        for i in np.random.default_rng(seed).permutation(len(records)):
            number,fixed,variable=records[i]
            digest=hashlib.sha256(fixed.tobytes()+variable.tobytes()).hexdigest()
            if digest in seen: continue
            seen.add(digest);chosen.append((fixed,variable));ids.append(number)
            if len(chosen)==count: break
        assert len(chosen)==count
        selected[split]=(np.stack([x[0] for x in chosen]),np.stack([x[1] for x in chosen]))
        manifest[split]=dict(file=str(path),source='https://github.com/google-deepmind/boxoban-levels',
                             file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),level_ids=ids)
    manifest['policy']='Random subsets; exact duplicate layouts excluded across both splits. Validation is not official test.'
    return selected,manifest


class WrappedState(NamedTuple):
    board: object
    rng: object
    last: object
    steps: object
    episodes: object
    solves: object
    episode_return: object
    return_sum: object
    episode_max_boxes: object
    max_boxes_sum: object


class StackedState(NamedTuple):
    base: WrappedState
    frames: object

    @property
    def board(self): return self.base.board
    @property
    def last(self): return self.base.last
    @property
    def steps(self): return self.base.steps
    @property
    def episodes(self): return self.base.episodes
    @property
    def solves(self): return self.base.solves
    @property
    def return_sum(self): return self.base.return_sum
    @property
    def episode_max_boxes(self): return self.base.episode_max_boxes


class DiscoSokoban:
    def __init__(self,boards,batch_size,eval_mode=False,num_boxes=4,terminal_observation_reset=False):
        self.batch_size=batch_size
        self.num_boxes=num_boxes
        self.terminal_observation_reset=terminal_observation_reset
        self.levels=Levels(*boards)
        self.core=(Sokoban(generator=self.levels,time_limit=120) if num_boxes==4 else
                   BoxCountSokoban(num_boxes=num_boxes,generator=self.levels,time_limit=120))
        self.eval_mode=eval_mode

    def single_observation_spec(self):
        return {'observation':specs.Array((10,10,4),np.float32)}

    def single_action_spec(self):
        return specs.BoundedArray((),np.int32,0,3)

    @staticmethod
    def boxes(board):
        return ((board.fixed_grid==2)&(board.variable_grid==4)).sum()

    @staticmethod
    def corner_deadlock(board):
        walls=board.fixed_grid==1
        vertical=jnp.roll(walls,1,0)|jnp.roll(walls,-1,0)
        horizontal=jnp.roll(walls,1,1)|jnp.roll(walls,-1,1)
        return jnp.any((board.variable_grid==4)&(board.fixed_grid!=2)&vertical&horizontal)

    def timestep(self,s,reward,first=False):
        board=s.board
        obs=jnp.stack([board.fixed_grid==1,board.fixed_grid==2,
                       board.variable_grid==4,board.variable_grid==3],axis=-1).astype(jnp.float32)
        return types.EnvironmentTimestep(observation={'observation':obs},
            step_type=jnp.where(s.last,2,jnp.where(first,0,1)).astype(jnp.int32),
            reward=jnp.asarray(reward,jnp.float32))

    def _initial(self,key,index=None):
        key,bkey=jax.random.split(key)
        board=self.levels(bkey) if index is None else self.levels.at(bkey,index)
        z=jnp.array(0,jnp.int32);f=jnp.array(0.,jnp.float32)
        s=WrappedState(board,key,jnp.array(False),z,z,z,f,f,self.boxes(board),f)
        return s,self.timestep(s,0.,True)

    def reset(self,key):
        return jax.vmap(self._initial)(jax.random.split(key,self.batch_size))

    def reset_ids(self,key,ids):
        return jax.vmap(self._initial)(jax.random.split(key,len(ids)),ids)

    def _step(self,s,action):
        def after_terminal(s):
            if self.eval_mode: return s,self.timestep(s,0.)
            new,_=self._initial(s.rng)
            new=new._replace(steps=s.steps,episodes=s.episodes,solves=s.solves,
                return_sum=s.return_sum,max_boxes_sum=s.max_boxes_sum)
            return new,self.timestep(new,0.,True)
        def move(s):
            board,ts=self.core.step(s.board,action)
            boxes=self.boxes(board)
            last=ts.last()
            ret=s.episode_return+ts.reward
            maximum=jnp.maximum(s.episode_max_boxes,boxes)
            ns=s._replace(board=board,last=last,steps=s.steps+1,
                episodes=s.episodes+last.astype(jnp.int32),
                solves=s.solves+(last&(boxes==self.num_boxes)).astype(jnp.int32),episode_return=ret,
                return_sum=s.return_sum+jnp.where(last,ret,0.),episode_max_boxes=maximum,
                max_boxes_sum=s.max_boxes_sum+jnp.where(last,maximum,0.))
            timestep=self.timestep(ns,ts.reward)
            if self.terminal_observation_reset and not self.eval_mode:
                # Match the release's LAST observation convention while keeping
                # our explicit nonphysical reset transition and true counters.
                # The same key is consumed by after_terminal on the next call.
                observation=jax.lax.cond(last,
                    lambda _:self._initial(ns.rng)[1].observation,
                    lambda _:timestep.observation,operand=None)
                timestep=timestep.replace(observation=observation)
            return ns,timestep
        return jax.lax.cond(s.last,after_terminal,move,s)

    def step(self,s,actions):
        return jax.vmap(self._step)(s,actions)


class StackedSokoban(DiscoSokoban):
    """Channel-stacked history; original dynamics/rewards and explicit resets."""
    def __init__(self,boards,batch_size,eval_mode=False,frame_stack=4,num_boxes=4,terminal_observation_reset=False):
        super().__init__(boards,batch_size,eval_mode,num_boxes,terminal_observation_reset)
        assert frame_stack>=1
        self.frame_stack=frame_stack

    def single_observation_spec(self):
        return {'observation':specs.Array((10,10,4*self.frame_stack),np.float32)}

    def _stack_initial(self,base,ts):
        frames=jnp.concatenate([ts.observation['observation']]*self.frame_stack,axis=-1)
        return StackedState(base,frames),ts.replace(observation={'observation':frames})

    def reset(self,key):
        return self._stack_initial(*super().reset(key))

    def reset_ids(self,key,ids):
        return self._stack_initial(*super().reset_ids(key,ids))

    def step(self,s,actions):
        base,ts=super().step(s.base,actions)
        obs=ts.observation['observation']
        shifted=jnp.concatenate([s.frames[...,4:],obs],axis=-1)
        reset=jnp.concatenate([obs]*self.frame_stack,axis=-1)
        should_reset=ts.step_type==0
        if self.terminal_observation_reset and not self.eval_mode:
            should_reset=should_reset|(ts.step_type==2)
        frames=jnp.where(should_reset[:,None,None,None],reset,shifted)
        return StackedState(base,frames),ts.replace(observation={'observation':frames})


def make_env(boards,batch_size,eval_mode=False,frame_stack=1,num_boxes=4,terminal_observation_reset=False):
    if frame_stack==1: return DiscoSokoban(boards,batch_size,eval_mode,num_boxes,terminal_observation_reset)
    return StackedSokoban(boards,batch_size,eval_mode,frame_stack,num_boxes,terminal_observation_reset)
