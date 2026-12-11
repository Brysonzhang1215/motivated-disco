import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_start_curriculum import PHASES, practice_boards


def test_all_reset_positions_are_actual_prefixes_and_pay_only_on_completion():
    fixed, variable = practice_boards()
    actions = [1, 3, 2, 2, 1]
    key = jax.random.PRNGKey(16)
    env = DiagnosticEnv(fixed_board(2), 1, eval_mode=True)
    state, ts = env.reset(key)
    step = jax.jit(env.step)
    for i, action in enumerate(actions):
        np.testing.assert_array_equal(state.board.variable_grid[0], variable[4-i])
        np.testing.assert_array_equal(state.board.fixed_grid[0], fixed[4-i])
        assert float(ts.reward[0]) == 0 and not bool(state.last[0])
        state, ts = step(state, jnp.array([action]))
    assert int(state.solves[0]) == 1 and float(ts.reward[0]) == 10
    assert PHASES[-1][1] == (4,)

    env = DiagnosticEnv((fixed, variable), 5, eval_mode=True)
    state, ts = env.reset_ids(key, jnp.arange(5))
    np.testing.assert_array_equal(state.board.variable_grid, variable)
    frame = np.asarray(ts.observation['observation'])
    for index in (4, 8, 12):
        np.testing.assert_array_equal(frame[..., :4], frame[..., index:index+4])
    np.testing.assert_array_equal(state.steps, np.zeros(5))
