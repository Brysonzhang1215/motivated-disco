"""Validate every edge used to label irrecoverable positions against the actual game."""
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.sokoban_env import BoardState
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_solvable_credit import graph


def test_reachable_states_and_terminal_rewards_against_jumanji():
    indices, successors, distance = graph()
    boards = fixed_board(2)
    env = DiagnosticEnv(boards, 1, num_boxes=2)
    grids = np.zeros((len(indices),10,10),dtype=np.uint8)
    positions = np.empty((len(indices),2),dtype=np.int32)
    for (player, boxes), i in indices.items():
        grids[i][player] = 3
        positions[i] = player
        for box in boxes:
            grids[i][box] = 4

    def step(grid, position, action):
        state = BoardState(key=jax.random.PRNGKey(0),fixed_grid=jnp.asarray(boards[0][0]),
                           variable_grid=grid,agent_location=position,step_count=jnp.int32(0))
        new, ts = env.core.step(state,action)
        return new.variable_grid,ts.reward,ts.last()

    physical_step = jax.jit(jax.vmap(step))
    origins, actions = np.nonzero(np.broadcast_to((distance>0)[:,None],successors.shape))
    for start in range(0,len(origins),1024):
        src = origins[start:start+1024]
        act = actions[start:start+1024].astype(np.int32)
        next_grid, reward, done = physical_step(grids[src],positions[src],act)
        dest = successors[src,act]
        np.testing.assert_array_equal(next_grid,grids[dest])
        np.testing.assert_array_equal(done,distance[dest]==0)
        np.testing.assert_array_equal(reward,10*(distance[dest]==0))
