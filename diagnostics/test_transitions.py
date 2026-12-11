"""Regression tests for incoming rewards, solved LAST and timeout/reset transitions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from disco_rl import types
from disco_experiments.release_train import collect_fn
from diagnostics.env import DiagnosticEnv,fixed_board

class RightAgent:
    def actor_step(self,params,key,ts,state):
        b=ts.reward.shape[0];logits=jnp.zeros((b,4))
        return types.ActorTimestep(observations=ts.observation,actions=jnp.ones(b,jnp.int32),
            agent_outs={'logits':logits},logits=logits,rewards=ts.reward,discounts=ts.step_type!=2,states={}),{}

@pytest.mark.parametrize('reward_mode,expected',[('sparse',10.),('dense',10.9)])
def test_reward_alignment_including_solve_and_dummy_reset(reward_mode,expected):
    env=DiagnosticEnv(fixed_board(1),1,num_boxes=1,reward_mode=reward_mode)
    s,ts=env.reset(jax.random.PRNGKey(0))
    _,s,ts,r,rewards,endings=collect_fn(env,RightAgent(),3)({}, {},s,ts,jax.random.PRNGKey(1))
    np.testing.assert_allclose(r.rewards[:,0],[0,expected,0,expected],rtol=1e-6)
    np.testing.assert_allclose(r.rewards[1:],rewards)
    np.testing.assert_array_equal(r.discounts[:,0],[1,0,1,0])
    np.testing.assert_array_equal(endings[:,0],[2,0,2])
    assert int(s.solves[0])==int(s.episodes[0])==2 and int(s.steps[0])==2
    # Both solving actions enter the loss, only the nonphysical reset is masked.
    np.testing.assert_array_equal(r.discounts[:-1,0],[1,0,1])
    terminal=r.observations['observation'][1,0]
    initial=r.observations['observation'][0,0]
    np.testing.assert_array_equal(terminal,initial)
    for i in range(4):np.testing.assert_array_equal(terminal[...,4*i:4*i+4],terminal[...,:4])

def test_split_rollout_preserves_boundary_reward_without_executing_bootstrap():
    env=DiagnosticEnv(fixed_board(1),1,num_boxes=1)
    s,ts=env.reset(jax.random.PRNGKey(0));collect=collect_fn(env,RightAgent(),1)
    actor,s,ts,a,_,_=collect({}, {},s,ts,jax.random.PRNGKey(1))
    _,s,_,b,_,_=collect({},actor,s,ts,jax.random.PRNGKey(2))
    np.testing.assert_array_equal(a.rewards[-1],b.rewards[0])
    assert int(s.steps[0])==1 and int(s.solves[0])==1
    np.testing.assert_array_equal(b.rewards[1:],[ [0.] ])

def test_timeout_is_terminal_with_no_completion_bonus():
    env=DiagnosticEnv(fixed_board(2),1,time_limit=2)
    s,ts=env.reset(jax.random.PRNGKey(0));step=jax.jit(env.step)
    s,ts=step(s,jnp.array([0],jnp.int32));assert int(ts.step_type[0])==1 and float(ts.reward[0])==0
    s,ts=step(s,jnp.array([0],jnp.int32));assert int(ts.step_type[0])==2 and float(ts.reward[0])==0
    assert int(s.episodes[0])==1 and int(s.solves[0])==0
    s,ts=step(s,jnp.array([0],jnp.int32));assert int(ts.step_type[0])==0 and int(s.steps[0])==2

def test_absorbing_evaluation_counts_solve_and_return_once():
    env=DiagnosticEnv(fixed_board(1),1,num_boxes=1,eval_mode=True)
    s,ts=env.reset(jax.random.PRNGKey(0));step=jax.jit(env.step)
    s,ts=step(s,jnp.array([1],jnp.int32));assert float(ts.reward[0])==10
    for _ in range(3):s,ts=step(s,jnp.array([1],jnp.int32))
    assert int(s.solves[0])==1 and int(s.episodes[0])==1 and float(s.return_sum[0])==10 and float(ts.reward[0])==0

def test_official_reset_variant_moves_immediately_after_last():
    env=DiagnosticEnv(fixed_board(1),1,num_boxes=1,reset_mode='official')
    s,ts=env.reset(jax.random.PRNGKey(0));step=jax.jit(env.step)
    s,ts=step(s,jnp.array([1],jnp.int32));assert int(s.steps[0])==1
    s,ts=step(s,jnp.array([0],jnp.int32));assert int(s.steps[0])==2 and int(ts.step_type[0])==1

@pytest.mark.parametrize('reward_mode,expected',[('sparse',0.),('dense',.9)])
def test_nonterminal_box_placement_is_not_shaped_in_sparse_control(reward_mode,expected):
    env=DiagnosticEnv(fixed_board(2),1,reward_mode=reward_mode)
    s,ts=env.reset(jax.random.PRNGKey(0))
    s,ts=jax.jit(env.step)(s,jnp.array([1],jnp.int32))
    assert int(ts.step_type[0])==1 and int(s.solves[0])==0 and int(env.boxes(jax.tree.map(lambda x:x[0],s.board)))==1
    np.testing.assert_allclose(ts.reward,[expected],rtol=1e-6)
