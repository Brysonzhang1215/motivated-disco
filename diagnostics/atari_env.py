"""Actual ALE Atari RAM adapter for the unchanged released Disco103 MLP.

RAM is normalized losslessly enough for float32 inference, never binarized.
Frames are repeated initially and after every game reset, preventing history
from crossing episodes. A training LAST records the final reward/discount and
the reset observation; its following LAST-to-FIRST call is nonphysical. Life
loss does not terminate an episode. No FIRE, no-op, reward clipping or shaping
wrapper is applied.
"""
import numpy as np
from dm_env import specs
from disco_rl import types


class AtariBatch:
    def __init__(self, game='ALE/SpaceInvaders-v5', batch_size=8, seed=0,
                 sticky=.25, frameskip=4, frame_stack=4, eval_mode=False,
                 seeds=None, episode_cap=27000, env_factory=None):
        if batch_size < 1 or frameskip < 1 or frame_stack < 1 or episode_cap < 1:
            raise ValueError('Batch size, frame skip/stack and cap must be positive')
        self.batch_size=int(batch_size);self.game_name=game
        self.eval_mode=bool(eval_mode);self.frameskip=int(frameskip)
        self.frame_stack=int(frame_stack);self.episode_cap=int(episode_cap)
        self.seeds=list(map(int,seeds)) if seeds is not None else [int(seed)*100000+i for i in range(batch_size)]
        if len(self.seeds)!=batch_size:raise ValueError('Need one initial seed per emulator')
        if env_factory is None:
            import ale_py
            import gymnasium as gym
            gym.register_envs(ale_py)
            env_factory=gym.make
        self.games=[]
        self.stacked=np.empty((batch_size,frame_stack,128),np.uint8)
        self.last=np.zeros(batch_size,bool)
        self.steps=0;self.frames=0
        self.episodes=np.zeros(batch_size,np.int64)
        self.terminated=np.zeros(batch_size,np.int64)
        self.truncated=np.zeros(batch_size,np.int64)
        self.running_return=np.zeros(batch_size,np.float32)
        self.running_length=np.zeros(batch_size,np.int64)
        self.running_frames=np.zeros(batch_size,np.int64)
        self.completed_return=np.zeros(batch_size,np.float32)
        self.completed_length=np.zeros(batch_size,np.int64)
        self.completed_frames=np.zeros(batch_size,np.int64)
        self.finished_scores=[];self.finished_episodes=[]
        try:
            for i,value in enumerate(self.seeds):
                game_env=env_factory(game,obs_type='ram',frameskip=frameskip,
                    repeat_action_probability=sticky,full_action_space=False,
                    max_episode_steps=None,
                    max_num_frames_per_episode=episode_cap*frameskip)
                self.games.append(game_env)
                self._reset(i,value)
                if tuple(game_env.observation_space.shape)!=(128,):
                    raise ValueError('Expected actual Atari 128-byte RAM observations')
            self.num_actions=int(self.games[0].action_space.n)
            if any(int(g.action_space.n)!=self.num_actions for g in self.games):
                raise ValueError('All emulators must use the same action set')
            self._frame_number(self.games[0])  # Require measured, not estimated frames.
        except Exception:
            self.close();raise
        self.ts=self.timestep(np.zeros(batch_size,np.float32),np.zeros(batch_size,np.int32))

    @staticmethod
    def _ram(observation):
        array=np.asarray(observation)
        if array.shape!=(128,) or array.dtype!=np.uint8:
            raise ValueError(f'Expected uint8 RAM[128], got {array.shape}/{array.dtype}')
        return array

    @staticmethod
    def _frame_number(game):
        ale=game.unwrapped.ale
        return int(ale.getEpisodeFrameNumber())

    def _reset(self,index,seed=None):
        observation,_=self.games[index].reset(seed=seed)
        self.stacked[index]=self._ram(observation)[None]

    @property
    def agent_decisions(self):return self.steps

    @property
    def emulator_frames(self):return self.frames

    def single_observation_spec(self):
        return {'observation':specs.Array((self.frame_stack*128,),np.float32)}

    def single_action_spec(self):
        return specs.BoundedArray((),np.int32,0,self.num_actions-1)

    def timestep(self,rewards,step_types):
        observation=self.stacked.reshape(self.batch_size,-1).astype(np.float32)/np.float32(255.)
        return types.EnvironmentTimestep(observation={'observation':observation},
            reward=np.asarray(rewards,np.float32),step_type=np.asarray(step_types,np.int32))

    def step(self,actions):
        actions=np.asarray(actions)
        if actions.shape!=(self.batch_size,) or not np.issubdtype(actions.dtype,np.integer):
            raise ValueError('Expected one integer action per emulator')
        if np.any((actions<0)|(actions>=self.num_actions)):
            raise ValueError('Action outside minimal action set')
        rewards=np.zeros(self.batch_size,np.float32)
        kinds=np.ones(self.batch_size,np.int32)
        for i,(game,action) in enumerate(zip(self.games,actions)):
            if self.last[i]:
                if self.eval_mode:kinds[i]=2
                else:self.last[i]=False;kinds[i]=0
                continue
            before=self._frame_number(game)
            observation,reward,terminated,truncated,_=game.step(int(action))
            elapsed=self._frame_number(game)-before
            if elapsed<0 or elapsed>self.frameskip:
                raise RuntimeError(f'Unexpected ALE frame counter delta {elapsed}')
            self.steps+=1;self.frames+=elapsed
            self.running_return[i]+=float(reward)
            self.running_length[i]+=1;self.running_frames[i]+=elapsed
            self.stacked[i,:-1]=self.stacked[i,1:]
            self.stacked[i,-1]=self._ram(observation)
            rewards[i]=reward
            capped=self.running_length[i]>=self.episode_cap
            truncated=bool(truncated or (capped and not terminated))
            if bool(terminated) or truncated:
                self.last[i]=True;kinds[i]=2;self.episodes[i]+=1
                self.terminated[i]+=bool(terminated);self.truncated[i]+=truncated
                self.completed_return[i]=self.running_return[i]
                self.completed_length[i]=self.running_length[i]
                self.completed_frames[i]=self.running_frames[i]
                self.finished_scores.append(float(self.running_return[i]))
                self.finished_episodes.append(dict(stream=i,episode=int(self.episodes[i]),
                    external_return=float(self.running_return[i]),
                    agent_decisions=int(self.running_length[i]),
                    emulator_frames=int(self.running_frames[i]),
                    terminated=bool(terminated),truncated=truncated))
                self.running_return[i]=0.;self.running_length[i]=0;self.running_frames[i]=0
                if not self.eval_mode:self._reset(i)
        self.ts=self.timestep(rewards,kinds)
        return self.ts

    def scores(self):return np.where(self.last,self.completed_return,self.running_return)

    def lengths(self):return np.where(self.last,self.completed_length,self.running_length)

    def close(self):
        for game in self.games:game.close()
