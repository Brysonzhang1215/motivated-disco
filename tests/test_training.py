import disco_experiments
import jax
import jax.numpy as jnp
import numpy as np
import pickle
from disco_experiments.agents import create_agent, load_disco103
from disco_experiments.envs import Gridworld
from disco_experiments.runner import keys_for, make_functions


def test_official_weights_match_and_independent_lifetimes_update():
    env = Gridworld('random_abc')
    init, chunk, agent = make_functions(env, 'disco', 4, 1)
    eta = load_disco103()
    expected,_ = jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(expected) == jax.tree.structure(eta)
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(eta)):
        assert a.shape == b.shape and a.dtype == b.dtype
    states = init(keys_for(5,2,0),keys_for(5,2,1))
    after,metrics = chunk(states,eta)
    assert np.isfinite(np.asarray(metrics)).all()
    delta = sum(float(jnp.square(a-b).sum()) for a,b in zip(jax.tree.leaves(states.learner.params),jax.tree.leaves(after.learner.params)))
    assert delta > 0
    # Saved RNG, optimizer and meta-state must yield exact continuation.
    restored = jax.device_put(pickle.loads(pickle.dumps(jax.device_get(after))))
    continued,_ = chunk(after,eta)
    resumed,_ = chunk(restored,eta)
    for a,b in zip(jax.tree.leaves(continued),jax.tree.leaves(resumed)):
        np.testing.assert_array_equal(a,b)
    # Alter ONLY lane 1's task. Lane 0's update must be bitwise identical.
    changed = states._replace(env=states.env._replace(values=states.env.values.at[1].set(jnp.array([9.,9.,9.]))))
    other,_ = chunk(changed,eta)
    for a,b in zip(jax.tree.leaves(after.learner),jax.tree.leaves(other.learner)):
        np.testing.assert_array_equal(np.asarray(a)[0],np.asarray(b)[0])


def test_rollouts_account_for_every_transition():
    env = Gridworld('empty_rooms')
    init,chunk,_ = make_functions(env,'actor_critic',8,1)
    s = init(keys_for(7,1,0),keys_for(7,1,1))
    # Faraway hidden goal ensures no terminal/reset in these sixteen actions.
    s = s._replace(env=s.env._replace(goal=jnp.array([[11,11]])))
    s,_ = chunk(s,{})
    assert int(s.env.steps[0]) == 8
    s,_ = chunk(s,{})
    assert int(s.env.steps[0]) == 16
