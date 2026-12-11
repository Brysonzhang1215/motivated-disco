import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diagnostics.disco import collector
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_early_terminal import DeadlockTrainingEnv
from diagnostics.sokoban_solvable_credit import graph
from diagnostics.test_transitions import RightAgent
from disco_experiments.sokoban_env import BoardState


def test_exhaustive_deadlock_lookup():
    ids, _, distance = graph()
    core = DeadlockTrainingEnv(fixed_board(2), 1).core
    positions = np.empty((len(ids), 2), np.int32)
    grids = np.zeros((len(ids), 10, 10), np.uint8)
    against_outer_wall = np.zeros(len(ids), bool)
    for (player, boxes), index in ids.items():
        grids[index][player] = 3
        positions[index] = player
        for box in boxes:
            grids[index][box] = 4
            # Both goals are interior. A box on the outside row/column can
            # never be pushed back inward because the player would need
            # to stand in a wall. The converse is checked for this board.
            if any(c in (2,6) for c in box):
                against_outer_wall[index] = True
    def check(grid, position):
        board = BoardState(variable_grid=grid, agent_location=position,
                           fixed_grid=fixed_board(2)[0][0], key=jax.random.PRNGKey(0), step_count=jnp.int32(1))
        return core.irrecoverable(board)
    actual = jax.jit(jax.vmap(check))(grids, positions)
    np.testing.assert_array_equal(actual, distance == 10**6)
    np.testing.assert_array_equal(actual, against_outer_wall)


def test_blocked_terminal_real_transition_then_normal_reset():
    env = DeadlockTrainingEnv(fixed_board(2), 1)
    key = jax.random.PRNGKey(0)
    state, ts = env.reset(key)
    collect = collector(env, RightAgent(), length=3, count_early=True)
    _, state, _, rollout, counts, _ = collect({}, {}, state, ts, key)
    np.testing.assert_array_equal(rollout.rewards[:,0], [0,0,0,0])
    np.testing.assert_array_equal(rollout.discounts[:,0], [1,1,0,1])
    np.testing.assert_array_equal(rollout.observations['observation'][2], ts.observation['observation'])
    np.testing.assert_array_equal(rollout.observations['observation'][3], ts.observation['observation'])
    assert int(counts[1]) == 1 and int(state.steps[0]) == 2
    assert int(state.episodes[0]) == 1 and int(state.solves[0]) == 0
    original = DiagnosticEnv(fixed_board(2),1,num_boxes=2,eval_mode=True)
    state, _ = original.reset(key)
    for _ in range(2):
        state, ts = original.step(state,jnp.array([1]))
    assert int(ts.step_type[0]) == 1 and int(state.episodes[0]) == 0


@pytest.mark.parametrize('actions,limit,expected', [([1,3,2,2,1],120,10.), ([0,0],2,0.)])
def test_normal_solve_and_timeout(actions,limit,expected):
    env = DeadlockTrainingEnv(fixed_board(2),1,time_limit=limit)
    state, _ = env.reset(jax.random.PRNGKey(0))
    take_step = jax.jit(env.step)
    for i,a in enumerate(actions):
        state, ts = take_step(state,jnp.array([a]))
        if i < len(actions)-1:
            assert int(ts.step_type[0]) == 1 and float(ts.reward[0]) == 0
    assert int(ts.step_type[0])==2 and float(ts.reward[0])==expected
    assert int(state.episodes[0])==1 and int(state.solves[0])==int(expected>0)
    assert float(state.return_sum[0])==expected


def test_rejects_other_layouts():
    with pytest.raises(ValueError):
        DeadlockTrainingEnv(fixed_board(1),1)


def test_irrecoverable_push_on_last_allowed_move_counts_as_timeout():
    env = DeadlockTrainingEnv(fixed_board(2),1,time_limit=2)
    key = jax.random.PRNGKey(1)
    initial, ts = env.reset(key)
    _, final, _, rollout, counters, _ = collector(
        env, RightAgent(), length=2, count_early=True)({}, {}, initial, ts, key)
    assert bool(env.core.irrecoverable(jax.tree.map(lambda x:x[0],final.board)))
    assert int(counters[1])==0 and int(final.episodes[0])==1
    assert int(final.solves[0])==0 and not bool(rollout.discounts[-1,0])
