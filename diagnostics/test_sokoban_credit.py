"""Small independent checks for state replay and loop-erased credit labels."""
import numpy as np
from diagnostics.sokoban_credit_trace import episode_states,observations


def test_actual_five_step_solution_and_channel_order():
    states,roles,kept,solved=episode_states([1,3,2,2,1])
    assert solved and roles==['push_onto_goal','walk','walk','walk','solving_push']
    np.testing.assert_array_equal(kept,np.arange(5))
    obs=observations(states)
    assert obs.shape==(6,10,10,16)
    # Exact released channel order: wall, target, box, player.
    assert obs[0,3,4,2]==1 and obs[0,3,3,3]==1
    assert obs[0,3,5,1]==1 and obs[0,1,1,0]==1
    for i in range(4):np.testing.assert_array_equal(obs[0,...,i*4:(i+1)*4],obs[0,...,:4])
    # First push moved the top box onto its target and player into its old spot.
    assert obs[1,3,5,14]==1 and obs[1,3,4,15]==1
    np.testing.assert_array_equal(obs[1,...,:12],obs[0,...,4:])


def test_state_loops_are_removed_without_removing_the_solution():
    states,roles,kept,solved=episode_states([0,2,1,3,2,2,1])
    assert solved and states[0]==states[2]
    np.testing.assert_array_equal(kept,[2,3,4,5,6])
    # A blocked move is a self-loop, so removing it keeps only real progress.
    _,roles,kept,solved=episode_states([0,0,2,1,3,2,2,1])
    assert roles[1]=='blocked' and solved
    np.testing.assert_array_equal(kept,[3,4,5,6,7])


def test_failed_replay_is_not_classified_as_a_solution():
    _,roles,kept,solved=episode_states([1,1,2,2,2])
    assert not solved and 'solving_push' not in roles
