"""Thin batched adapter around pinned, unmodified official MinAtar games."""
import numpy as np
from dm_env import specs
from minatar import Environment
from disco_rl import types


class MinAtarBatch:
    def __init__(self,game,batch_size,seed=0,sticky=.1,ramping=True,eval_mode=False,seeds=None):
        self.batch_size=batch_size;self.game_name=game;self.eval_mode=eval_mode
        seeds=list(seeds) if seeds is not None else [seed*100000+i for i in range(batch_size)]
        assert len(seeds)==batch_size
        self.games=[]
        for value in seeds:
            game_env=Environment(game,sticky_action_prob=sticky,difficulty_ramping=ramping)
            game_env.seed(int(value));game_env.reset();self.games.append(game_env)
        self.last=np.zeros(batch_size,bool);self.steps=0
        self.episodes=np.zeros(batch_size,np.int64)
        self.running_return=np.zeros(batch_size,np.float32);self.running_length=np.zeros(batch_size,np.int64)
        self.completed_return=np.zeros(batch_size,np.float32);self.completed_length=np.zeros(batch_size,np.int64)
        self.finished_scores=[]
        self.ts=self.timestep(np.zeros(batch_size,np.float32),np.zeros(batch_size,np.int32))

    def single_observation_spec(self):
        return {'observation':specs.Array(tuple(self.games[0].state_shape()),np.float32)}

    def single_action_spec(self):return specs.BoundedArray((),np.int32,0,self.games[0].num_actions()-1)

    def timestep(self,rewards,step_types):
        return types.EnvironmentTimestep(observation={'observation':np.stack([g.state() for g in self.games]).astype(np.float32)},
            reward=np.asarray(rewards,np.float32),step_type=np.asarray(step_types,np.int32))

    def step(self,actions):
        actions=np.asarray(actions,np.int32);assert actions.shape==(self.batch_size,)
        reward=np.zeros(self.batch_size,np.float32);kind=np.ones(self.batch_size,np.int32)
        for i,(game,action) in enumerate(zip(self.games,actions)):
            if self.last[i]:
                if self.eval_mode:kind[i]=2
                else:self.last[i]=False;kind[i]=0
                continue
            r,done=game.act(int(action));reward[i]=r;self.steps+=1
            self.running_return[i]+=r;self.running_length[i]+=1
            if done:
                self.last[i]=True;kind[i]=2;self.episodes[i]+=1
                self.completed_return[i]=self.running_return[i];self.completed_length[i]=self.running_length[i]
                self.finished_scores.append(float(self.running_return[i]))
                self.running_return[i]=0.;self.running_length[i]=0
                if not self.eval_mode:game.reset()
        self.ts=self.timestep(reward,kind)
        return self.ts

    def scores(self):return np.where(self.last,self.completed_return,self.running_return)

    def lengths(self):return np.where(self.last,self.completed_length,self.running_length)
