"""A reset-only curriculum of physical positions on the original fixed board."""
import numpy as np

from diagnostics.env import DiagnosticEnv, fixed_board
from diagnostics.sokoban_credit_trace import episode_states

# IDs are distances to completion along a verified shortest solution, minus one.
# Multiplicity gives the probability of selecting a board at a real reset.
PHASES = (
    (0, (0, 0, 0, 0, 1, 1, 2, 3)),
    (25_000, (0, 1, 2, 3, 4)),
    (75_000, (0, 1, 2, 3, 4, 4, 4, 4)),
    (150_000, (4,)),
)


def practice_boards():
    fixed, original = fixed_board(2)
    states, _, _, solved = episode_states([1, 3, 2, 2, 1])
    if not solved:
        raise ValueError('Prefix sequence does not solve the original fixed board')
    grids = []
    for player, boxes in reversed(states[:-1]):
        variable = np.zeros_like(original[0])
        variable[player] = 3
        for box in boxes:
            variable[box] = 4
        grids.append(variable)
    np.testing.assert_array_equal(grids[-1], original[0])
    return np.repeat(fixed, len(grids), axis=0), np.stack(grids)


def phase_environments():
    fixed, variable = practice_boards()
    return [(start, DiagnosticEnv((fixed[list(ids)], variable[list(ids)]), 2))
            for start, ids in PHASES]
