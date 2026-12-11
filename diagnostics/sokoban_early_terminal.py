"""Training-only zero-reward terminals for irrecoverable fixed two-box states."""
import jax.numpy as jnp
import numpy as np
from jumanji.types import StepType

from disco_experiments.sokoban_env import BoxCountSokoban
from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_solvable_credit import graph


def room_index(position):
    row, col = position
    return 5 * (row - 2) + col - 2


def deadlock_table():
    indices, _, distances = graph()
    table = np.zeros((25, 25, 25), dtype=bool)
    for (player, boxes), index in indices.items():
        a, b = sorted(room_index(box) for box in boxes)
        table[room_index(player), a, b] = distances[index] == 10**6
    return table


class DeadlockCore(BoxCountSokoban):
    def __init__(self, generator, reward_fn, time_limit):
        super().__init__(num_boxes=2, generator=generator, time_limit=time_limit)
        self.reward_fn = reward_fn
        self.table = jnp.asarray(deadlock_table())

    def irrecoverable(self, board):
        boxes = (board.variable_grid[2:7, 2:7] == 4).reshape(-1)
        cells = jnp.arange(25)
        first = jnp.min(jnp.where(boxes, cells, 25))
        second = jnp.max(jnp.where(boxes, cells, -1))
        return self.table[room_index(board.agent_location), first, second]

    def step(self, state, action):
        board, ts = super().step(state, action)
        early = ~ts.last() & self.irrecoverable(board)
        return board, ts.replace(step_type=jnp.where(early, StepType.LAST, ts.step_type),
                                 discount=jnp.where(early, 0., ts.discount))


class DeadlockTrainingEnv(DiagnosticEnv):
    def __init__(self, boards, batch_size, *, time_limit=120):
        if not all(np.array_equal(a, b) for a, b in zip(boards, fixed_board(2))):
            raise ValueError('Exact deadlock table is specific to the fixed two-box puzzle')
        super().__init__(boards, batch_size, num_boxes=2, time_limit=time_limit)
        self.core = DeadlockCore(self.levels, self.core.reward_fn, time_limit)
