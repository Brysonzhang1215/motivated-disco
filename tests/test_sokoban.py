import disco_experiments
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from disco_experiments.sokoban_env import DiscoSokoban,StackedSokoban,prepare_data
from disco_experiments.sokoban_train import validate_continuation,replay_batch,build_agent
from disco_experiments.release_train import Replay
from disco_rl import types,agent as official


def test_continuation_allows_only_budget_extension():
    previous=dict(physical_steps=100,wall_limit_seconds=5,learning_rate=.0003,seed=0)
    validate_continuation(previous,dict(previous,physical_steps=200,wall_limit_seconds=10))
    with pytest.raises(AssertionError):
        validate_continuation(previous,dict(previous,physical_steps=200,learning_rate=.003))
    with pytest.raises(AssertionError):
        validate_continuation(previous,dict(previous,physical_steps=99))


def test_level_split_and_full_box_counts():
    data,_=prepare_data('data/boxoban')
    hashes=[]
    for fixed,var in data.values():
        assert np.all((fixed==2).sum(axis=(1,2))==4)
        assert np.all((var==4).sum(axis=(1,2))==4)
        hashes.extend((f.tobytes()+v.tobytes()) for f,v in zip(fixed,var))
    assert len(set(hashes))==384


def test_adapter_matches_official_dynamics_and_reset_mask():
    data,_=prepare_data('data/boxoban')
    env=DiscoSokoban(data['train'],1)
    s,ts=env.reset(jax.random.PRNGKey(0))
    one=jax.tree.map(lambda x:x[0],s)
    board,ref=env.core.step(one.board,jnp.array(1))
    ns,ts=jax.jit(env.step)(s,jnp.array([1]))
    np.testing.assert_array_equal(ns.board.variable_grid[0],board.variable_grid)
    assert float(ts.reward[0])==float(ref.reward)
    # Force the actual last physical move: the following action must reset
    # without consuming time or being assigned a training reward.
    s=s._replace(board=s.board.replace(step_count=jnp.array([119],jnp.int32)))
    last,ts=jax.jit(env.step)(s,jnp.array([1]))
    assert int(ts.step_type[0])==2 and int(last.steps[0])==1
    reset,ts=jax.jit(env.step)(last,jnp.array([1]))
    assert int(ts.step_type[0])==0 and float(ts.reward[0])==0
    assert int(reset.steps[0])==1 and int(reset.board.step_count[0])==0


def test_evaluation_has_one_attempt_per_level():
    data,_=prepare_data('data/boxoban')
    env=DiscoSokoban(data['valid'],4,eval_mode=True)
    s,_=env.reset_ids(jax.random.PRNGKey(4),jnp.arange(4))
    def body(s,_): return env.step(s,jnp.zeros(4,jnp.int32))[0],None
    s,_=jax.jit(lambda s:jax.lax.scan(body,s,None,length=150))(s)
    np.testing.assert_array_equal(s.steps,np.full(4,120))
    np.testing.assert_array_equal(s.episodes,np.ones(4))


def test_frame_history_and_episode_boundary():
    data,_=prepare_data('data/boxoban')
    plain=DiscoSokoban(data['train'],2)
    stacked=StackedSokoban(data['train'],2,frame_stack=4)
    key=jax.random.PRNGKey(6)
    base,ts=plain.reset(key);s,sts=stacked.reset(key)
    initial=ts.observation['observation']
    np.testing.assert_array_equal(sts.observation['observation'],np.concatenate([initial]*4,-1))
    actions=jnp.array([0,1],jnp.int32)
    _,next_ts=plain.step(base,actions)
    s,sts=jax.jit(stacked.step)(s,actions)
    np.testing.assert_array_equal(sts.observation['observation'][...,:12],np.concatenate([initial]*3,-1))
    np.testing.assert_array_equal(sts.observation['observation'][...,12:],next_ts.observation['observation'])
    # Any history from the preceding episode must disappear on reset.
    s=s._replace(base=s.base._replace(last=jnp.ones(2,dtype=bool)))
    s,sts=jax.jit(stacked.step)(s,actions)
    assert np.all(np.asarray(sts.step_type)==0)
    latest=np.asarray(sts.observation['observation'][...,-4:])
    np.testing.assert_array_equal(sts.observation['observation'],np.concatenate([latest]*4,-1))


def test_fresh_replay_mixture_uses_only_previous_data():
    def rollout(marker):
        x=np.full((3,2),marker,np.float32)
        return types.ActorRollout(observations=x[...,None],actions=x,rewards=x,
            discounts=np.ones_like(x),agent_outs={'logits':x[...,None]},states={},logits=x[...,None])
    replay=Replay(32,1)
    replay.add(rollout(10));replay.add(rollout(20))
    batch=replay_batch(replay,rollout(99),dict(actor_streams=2,replay_batch=6,fresh_trajectories=2))
    np.testing.assert_array_equal(batch.rewards[:,:2],np.full((3,2),99))
    assert set(np.unique(batch.rewards[:,2:])).issubset({10,20})
    assert replay.size==6


def test_default_agent_is_unchanged_and_decay_is_decoupled():
    data,_=prepare_data('data/boxoban')
    env=DiscoSokoban(data['train'],1)
    basic=build_agent(env,{'learning_rate':.0003})
    assert basic.settings.to_dict()==official.get_settings_disco().to_dict()
    calibrated=build_agent(env,{'learning_rate':.0003,'weight_decay':.1,'cosine_decay_updates':10})
    params={'w':jnp.array([2.],jnp.float32)}
    updates,_=calibrated._optimizer.update({'w':jnp.zeros(1)},calibrated._optimizer.init(params),params)
    np.testing.assert_allclose(updates['w'],[-.00006],rtol=1e-6)


def test_four_box_win_reward_and_reset_are_counted_once():
    # Four real boxes; fixture is one push from winning, used only for testing.
    fixed=np.zeros((1,10,10),np.uint8)
    fixed[:,[0,-1],:]=1;fixed[:,:,[0,-1]]=1
    variable=np.zeros_like(fixed)
    for r,c in [(2,2),(3,3),(4,4)]:
        fixed[0,r,c]=2;variable[0,r,c]=4
    fixed[0,5,6]=2;variable[0,5,5]=4;variable[0,5,4]=3
    env=DiscoSokoban((fixed,variable),1)
    state,_=env.reset(jax.random.PRNGKey(0))
    state,terminal=jax.jit(env.step)(state,jnp.array([1],jnp.int32))
    assert int(terminal.step_type[0])==2
    np.testing.assert_allclose(terminal.reward,[10.9],rtol=1e-6)
    assert int(state.solves[0])==1 and int(state.episodes[0])==1
    state,first=jax.jit(env.step)(state,jnp.array([1],jnp.int32))
    assert int(first.step_type[0])==0 and float(first.reward[0])==0
    assert int(state.steps[0])==1 and int(state.solves[0])==1 and int(state.episodes[0])==1
