import disco_experiments
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.envs import Gridworld, empty_rooms_map


def test_empty_rooms_topology():
    walls = empty_rooms_map()
    assert walls.shape == (13, 13)
    assert (~walls).sum() == 104
    # Flood-fill catches disconnected rooms and incorrectly transcribed doors.
    reached, todo = set(), [(3, 3)]
    while todo:
        y,x = todo.pop()
        if (y,x) in reached or walls[y,x]: continue
        reached.add((y,x))
        todo.extend((y+dy,x+dx) for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)])
    assert len(reached) == 104


def test_goal_invisible_fixed_reward_and_reset_transition():
    env = Gridworld('empty_rooms')
    s,ts = env.reset(jax.random.PRNGKey(0))
    alternative = s._replace(goal=jnp.array([10,10]))
    np.testing.assert_array_equal(env.observation(s), env.observation(alternative))
    s = s._replace(goal=jnp.array([3,4]))
    step = jax.jit(env.step)
    s, ts = step(s,jnp.array([3]))
    assert float(ts.reward[0]) == 1 and int(ts.step_type[0]) == 2
    assert int(s.episode) == 1 and int(s.steps) == 1
    goal = np.array(s.goal)
    s,ts = step(s,jnp.array([0]))
    assert int(ts.step_type[0]) == 0 and float(ts.reward[0]) == 0
    assert int(s.steps) == 1
    np.testing.assert_array_equal(s.pos,[3,3])
    np.testing.assert_array_equal(s.goal,goal)


def test_wall_block_and_exact_timeout():
    env = Gridworld('empty_rooms')
    s,_ = env.reset(jax.random.PRNGKey(1))
    s = s._replace(goal=jnp.array([11,11]), pos=jnp.array([1,1]))
    def body(s,_): return env.step(s,jnp.array([0]))[0], None
    s,_ = jax.jit(lambda s: jax.lax.scan(body,s,None,length=100))(s)
    np.testing.assert_array_equal(s.pos,[1,1])
    assert int(s.steps) == 100 and int(s.episode) == 1
    assert int(s.lengths[0]) == 100 and bool(s.terminal)


def test_abc_ranges_layouts_hidden_values_and_persistence():
    env = Gridworld('random_abc')
    states,_ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(7),256))
    v = np.array(states.values)
    assert np.all((v[:,0] >= -1) & (v[:,0] <= 1))
    assert np.all((v[:,1] >= -.5) & (v[:,1] <= 0))
    assert np.all((v[:,2] >= 0) & (v[:,2] <= .5))
    for objects in np.array(states.objects):
        assert len({tuple(x) for x in objects}) == 3
        assert not any(np.array_equal(x,[2,2]) for x in objects)
    s = jax.tree.map(lambda x:x[0],states)
    np.testing.assert_array_equal(env.observation(s),env.observation(s._replace(values=jnp.ones(3)*100)))
    s = s._replace(objects=jnp.array([[2,3],[0,0],[4,4]]))
    value = np.array(s.values)
    s,ts = jax.jit(env.step)(s,jnp.array([3]))
    assert float(ts.reward[0]) == value[0] and int(s.choices[0]) == 0
    s,ts = jax.jit(env.step)(s,jnp.array([3]))
    np.testing.assert_array_equal(s.values,value)
    assert not np.array_equal(s.objects,[[2,3],[0,0],[4,4]])


def test_finished_lifetime_is_absorbing():
    env = Gridworld('random_abc', episodes=1)
    s,_ = env.reset(jax.random.PRNGKey(9))
    s = s._replace(objects=jnp.array([[2,3],[0,0],[4,4]]))
    step = jax.jit(env.step)
    s,_ = step(s,jnp.array([3]))
    for _ in range(5):
        ns,ts = step(s,jnp.array([0]))
        for a,b in zip(jax.tree.leaves(s),jax.tree.leaves(ns)): np.testing.assert_array_equal(a,b)
        assert float(ts.reward[0]) == 0


def test_tasks_match_across_algorithms_and_differ_across_lanes():
    from disco_experiments.runner import keys_for
    keys = keys_for(11,4,1)
    np.testing.assert_array_equal(keys,keys_for(11,4,1))
    assert len({tuple(x) for x in np.array(keys)}) == 4


def test_abc_episode_layout_does_not_depend_on_policy_duration():
    env = Gridworld('random_abc')
    s,_ = env.reset(jax.random.PRNGKey(3))
    # Same task/episode, but the previous policy took a different number of
    # physical steps. The next episode must have the same object placements.
    a = s._replace(terminal=jnp.array(True), episode=jnp.array(4), steps=jnp.array(20))
    b = a._replace(steps=jnp.array(39))
    a,_ = jax.jit(env.step)(a,jnp.array([0]))
    b,_ = jax.jit(env.step)(b,jnp.array([1]))
    np.testing.assert_array_equal(a.objects,b.objects)
