"""Official MiniGrid Key Corridor: lossless partial-observation CPU adapter."""
import os
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
import gymnasium as gym
import minigrid
import numpy as np
from dm_env import specs
from disco_rl import types
from minigrid.core.constants import OBJECT_TO_IDX,COLOR_TO_IDX,STATE_TO_IDX

_OBJECT=np.eye(len(OBJECT_TO_IDX),dtype=np.float32)
_COLOR=np.eye(len(COLOR_TO_IDX),dtype=np.float32)
_STATE=np.eye(len(STATE_TO_IDX),dtype=np.float32)
_DIRECTION=np.eye(4,dtype=np.float32)


def encode_observation(obs):
    """Same image bits as OneHotPartialObsWrapper, plus public direction/mission."""
    image=np.asarray(obs['image'])
    prefix='pick up the '
    assert obs['mission'].startswith(prefix),obs['mission']
    color,kind=obs['mission'][len(prefix):].split()
    bits=np.concatenate([_OBJECT[image[...,0]],_COLOR[image[...,1]],_STATE[image[...,2]]],axis=-1)
    return np.concatenate([bits.reshape(-1),_DIRECTION[int(obs['direction'])],
        _COLOR[COLOR_TO_IDX[color]],_OBJECT[OBJECT_TO_IDX[kind]]]).astype(np.float32)


class KeyCorridorBatch:
    """All seven actions and native rewards/cap. Extra state is for logging only.

    Both success and the environment's default timeout end the finite episode.
    Native Disco's minimal timestep API represents both as LAST/discount0;
    the raw terminated/truncated distinction is retained in the event ledger.
    Training uses reset observations at LAST plus a masked nonphysical reset.
    """
    def __init__(self,env_id='MiniGrid-KeyCorridorS3R3-v0',batch_size=2,seed=0,seeds=None,eval_mode=False,training_seed_count=1000000):
        assert env_id.startswith('MiniGrid-KeyCorridor')
        if not isinstance(training_seed_count,int) or isinstance(training_seed_count,bool) or not 1<=training_seed_count<=1000000:
            raise ValueError('Training seed count must be an integer in1..1000000')
        self.training_seed_count=training_seed_count
        self.env_id=env_id;self.batch_size=batch_size;self.eval_mode=eval_mode
        self.rng=np.random.default_rng(51000+seed)
        self.games=[gym.make(env_id) for _ in range(batch_size)]
        self.raw=[None]*batch_size;self.terminal_observations=[None]*batch_size
        self.layout_seeds=np.zeros(batch_size,np.int64)
        self.last=np.zeros(batch_size,bool);self.steps=0
        self.episodes=np.zeros(batch_size,np.int64)
        self.running_return=np.zeros(batch_size,np.float32);self.running_length=np.zeros(batch_size,np.int64)
        self.completed_return=self.running_return.copy();self.completed_length=self.running_length.copy()
        self.current_milestones=np.zeros((batch_size,3),bool)
        self.completed_milestones=self.current_milestones.copy()
        self.initial_locked=np.zeros(batch_size,np.int32)
        self.final_terminated=np.zeros(batch_size,bool);self.final_truncated=np.zeros(batch_size,bool)
        self.finished_scores=[];self.finished_events=[]
        self.action_counts=np.zeros(7,np.int64)
        if seeds is not None:assert len(seeds)==batch_size
        for i in range(batch_size):self._reset(i,None if seeds is None else int(seeds[i]))
        self.max_steps=self.games[0].unwrapped.max_steps
        self.ts=self.timestep(np.zeros(batch_size,np.float32),np.zeros(batch_size,np.int32))

    def locked_count(self,i):
        return sum(x is not None and x.type=='door' and x.is_locked for x in self.games[i].unwrapped.grid.grid)

    def _reset(self,i,seed=None):
        value=int(self.rng.integers(0,getattr(self,'training_seed_count',1000000))) if seed is None else seed
        self.raw[i],_=self.games[i].reset(seed=value)
        self.layout_seeds[i]=value
        self.initial_locked[i]=self.locked_count(i)
        self.current_milestones[i]=[bool((self.raw[i]['image'][...,0]==OBJECT_TO_IDX['key']).any()),False,False]

    def single_observation_spec(self):
        return {'observation':specs.Array(encode_observation(self.raw[0]).shape,np.float32)}

    def single_action_spec(self):return specs.BoundedArray((),np.int32,0,6)

    def timestep(self,rewards,step_types):
        return types.EnvironmentTimestep(observation={'observation':np.stack([encode_observation(o) for o in self.raw])},
            reward=np.asarray(rewards,np.float32),step_type=np.asarray(step_types,np.int32))

    def step(self,actions):
        actions=np.asarray(actions,np.int32)
        assert actions.shape==(self.batch_size,) and np.all((actions>=0)&(actions<7))
        reward=np.zeros(self.batch_size,np.float32);kind=np.ones(self.batch_size,np.int32)
        for i,(game,action) in enumerate(zip(self.games,actions)):
            if self.last[i]:
                if self.eval_mode:kind[i]=2
                else:self.last[i]=False;kind[i]=0
                continue
            obs,r,terminated,truncated,_=game.step(int(action))
            self.raw[i]=obs;reward[i]=r;self.steps+=1;self.action_counts[int(action)]+=1
            self.running_return[i]+=r;self.running_length[i]+=1
            carrying=game.unwrapped.carrying
            self.current_milestones[i]|=np.array([
                (obs['image'][...,0]==OBJECT_TO_IDX['key']).any(),
                carrying is not None and carrying.type=='key',
                self.locked_count(i)<self.initial_locked[i]],bool)
            if terminated or truncated:
                self.last[i]=True;kind[i]=2;self.episodes[i]+=1
                self.final_terminated[i]=terminated;self.final_truncated[i]=truncated
                self.terminal_observations[i]=obs
                self.completed_return[i]=self.running_return[i];self.completed_length[i]=self.running_length[i]
                self.completed_milestones[i]=self.current_milestones[i]
                self.finished_scores.append(float(self.running_return[i]))
                self.finished_events.append(dict(layout_seed=int(self.layout_seeds[i]),reward=float(self.running_return[i]),
                    length=int(self.running_length[i]),success=bool(r>0),terminated=bool(terminated),truncated=bool(truncated),
                    key_seen=bool(self.current_milestones[i,0]),key_picked=bool(self.current_milestones[i,1]),
                    door_unlocked=bool(self.current_milestones[i,2])))
                self.running_return[i]=0.;self.running_length[i]=0
                if not self.eval_mode:self._reset(i)
        self.ts=self.timestep(reward,kind)
        return self.ts

    def scores(self):return np.where(self.last,self.completed_return,self.running_return)
    def lengths(self):return np.where(self.last,self.completed_length,self.running_length)
    def milestones(self):return np.where(self.last[:,None],self.completed_milestones,self.current_milestones)
