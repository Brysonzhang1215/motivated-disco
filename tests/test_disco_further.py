import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types, utils
from types import SimpleNamespace

from disco_experiments.disco_further import normalized_advantage, query_collector, value_transitions
from disco_experiments.intrinsic_experiment import build, make_lifetime


def test_value_critic_credits_the_action_that_solved_the_board():
    data = types.ActorRollout(observations={}, actions=jnp.zeros((4,1),int),
        rewards=jnp.array([[3.],[0.],[10.],[0.]]), discounts=jnp.array([[1],[1],[0],[1]],bool),
        agent_outs={}, states={}, logits=jnp.zeros((4,1,4)))
    shifted = value_transitions(data)
    np.testing.assert_array_equal(shifted.rewards[:-1,0], [0,10,0])
    np.testing.assert_array_equal(shifted.discounts[:-1,0], [1,0,1])
    np.testing.assert_array_equal(data.rewards[:,0], [3,0,10,0])


def test_advantage_scaling_matches_released_normalization_on_real_samples():
    ema = utils.MovingAverage(jnp.zeros(()), decay=.99, eps=1e-6)
    state = ema.update_state(jnp.array([1.,3.]),ema.init_state(),None)
    x = jnp.array([[100.,2.],[8.,-40.],[4.,6.]])
    real = jnp.array([[False,True],[True,False],[True,True]])
    critic = SimpleNamespace(config=SimpleNamespace(ema_decay=.99),_adv_ema=ema)
    actual = normalized_advantage(critic,SimpleNamespace(adv_ema_state=state),x,real)
    samples = x[real]
    expected = ema.normalize(samples,ema.update_state(samples,state,None))
    np.testing.assert_allclose(actual[real],expected,rtol=1e-6)


def test_ragged_query_uses_exact_physical_actions_and_real_bootstraps():
    env,agent=build({"agent_learning_rate":.0003},4,hybrid=False)
    key,state=make_lifetime(env,agent,32)(jax.random.PRNGKey(5))
    es=state.env_state
    es=es._replace(base=es.base._replace(last=es.last.at[0].set(True)))
    ts=state.timestep.replace(step_type=state.timestep.step_type.at[0].set(2))
    quota=jnp.array([8,9,10,11])
    end,ts,query,active,lengths=query_collector(env,agent)(
        state.learner.params,key,state.actor,es,ts,quota)
    np.testing.assert_array_equal(end.steps-es.steps,quota)
    np.testing.assert_array_equal(active.sum(0),quota)
    assert lengths[0]>=quota[0]+1
    np.testing.assert_array_equal(query.observations["observation"][-1],ts.observation["observation"])
    np.testing.assert_array_equal(query.rewards[-1],ts.reward)
