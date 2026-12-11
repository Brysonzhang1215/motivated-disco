"""ROM-independent adapter tests; real ALE smoke is recorded by the runner."""
from types import SimpleNamespace

import numpy as np
import pytest

from diagnostics.atari_env import AtariBatch


class FakeALE:
    def __init__(self, owner):self.owner=owner
    def getEpisodeFrameNumber(self):return self.owner.frames


class FakeGame:
    def __init__(self, terminal_at=2, native_truncated=False, **kwargs):
        self.action_space=SimpleNamespace(n=6)
        self.observation_space=SimpleNamespace(shape=(128,))
        self.unwrapped=self;self.ale=FakeALE(self)
        self.terminal_at=terminal_at;self.native_truncated=native_truncated
        self.calls=0;self.resets=[];self.reset_count=0;self.closed=False
        self.kwargs=kwargs

    def reset(self,seed=None):
        self.frames=0;self.calls=0;self.resets.append(seed);self.reset_count+=1
        return np.full(128,17+self.reset_count,np.uint8),{}

    def step(self,action):
        self.calls+=1;self.frames+=4
        done=self.calls==self.terminal_at
        observation=np.full(128,37+self.calls,np.uint8)
        return observation,float(self.calls*5),done and not self.native_truncated,done and self.native_truncated,{}

    def close(self):self.closed=True


def factory(**options):
    return lambda game,**kwargs:FakeGame(**options,**kwargs)


def test_ram_normalization_and_history_are_not_binary():
    env=AtariBatch(batch_size=1,env_factory=factory())
    first=env.ts.observation['observation'].reshape(1,4,128)
    np.testing.assert_allclose(first,np.float32(18)/255)
    assert env.single_observation_spec()['observation'].shape==(512,)
    env.step(np.array([1],np.int32))
    frame=env.ts.observation['observation'].reshape(1,4,128)
    np.testing.assert_allclose(frame[0,:3],18/255)
    np.testing.assert_allclose(frame[0,3],38/255)
    assert np.all((frame>0)&(frame<1))
    assert env.steps==1 and env.frames==4


def test_terminal_reward_alignment_reset_observation_and_dummy_transition():
    env=AtariBatch(batch_size=1,seeds=[123],env_factory=factory())
    incoming=[env.ts.reward.copy()];types=[env.ts.step_type.copy()]
    for _ in range(4):
        env.step(np.array([1],np.int32));incoming.append(env.ts.reward.copy());types.append(env.ts.step_type.copy())
    # Rewards are incoming; targets pair action[t] with rewards[t+1].
    np.testing.assert_array_equal(np.array(incoming)[:,0],[0,5,10,0,5])
    np.testing.assert_array_equal(np.array(types)[:,0],[0,1,2,0,1])
    np.testing.assert_array_equal(np.array(types[:-1])[:,0]!=2,[True,True,False,True])
    assert env.steps==3 and env.frames==12 and env.episodes[0]==1
    assert env.finished_scores==[15.] and env.completed_return[0]==15
    assert env.games[0].resets==[123,None]
    terminal=AtariBatch(batch_size=1,env_factory=factory())
    terminal.step(np.array([1],np.int32));terminal.step(np.array([1],np.int32))
    np.testing.assert_allclose(terminal.ts.observation['observation'],19/255)


def test_evaluation_last_absorbs_without_duplicate_reward_or_reset():
    env=AtariBatch(batch_size=1,eval_mode=True,env_factory=factory())
    env.step(np.array([1],np.int32));env.step(np.array([1],np.int32))
    final=env.ts.observation['observation'].copy()
    for _ in range(3):env.step(np.array([1],np.int32))
    assert env.steps==2 and env.frames==8 and env.episodes[0]==1
    assert env.ts.step_type[0]==2 and env.ts.reward[0]==0
    assert env.scores()[0]==15 and env.lengths()[0]==2
    assert env.games[0].resets==[0]
    np.testing.assert_array_equal(final,env.ts.observation['observation'])


@pytest.mark.parametrize('native', [False,True])
def test_cap_and_native_truncation_preserve_final_reward(native):
    env=AtariBatch(batch_size=1,episode_cap=2,eval_mode=True,
        env_factory=factory(terminal_at=2 if native else 99,native_truncated=native))
    env.step(np.array([0],np.int32));env.step(np.array([0],np.int32))
    assert env.ts.step_type[0]==2 and env.ts.reward[0]==10
    assert env.truncated[0]==1 and env.terminated[0]==0
    assert env.scores()[0]==15 and env.finished_episodes[0]['emulator_frames']==8


def test_protocol_kwargs_seeds_and_action_validation():
    env=AtariBatch(batch_size=2,seeds=[100,101],env_factory=factory())
    kwargs=env.games[0].kwargs
    assert kwargs['obs_type']=='ram' and kwargs['frameskip']==4
    assert kwargs['repeat_action_probability']==.25 and not kwargs['full_action_space']
    assert kwargs['max_num_frames_per_episode']==108000
    assert [g.resets[0] for g in env.games]==[100,101]
    with pytest.raises(ValueError):env.step(np.array([6,0],np.int32))
    with pytest.raises(ValueError):env.step(np.array([0,1],np.float32))
    assert env.steps==0
    env.close();assert all(g.closed for g in env.games)
