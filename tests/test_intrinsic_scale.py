import jax
import numpy as np
import pytest

from disco_experiments.intrinsic_experiment import build, discovery_move_schedule, make_lifetime
from disco_experiments.intrinsic_scale import finish_collection


def test_discovery_budget_comes_from_the_actual_larger_rollouts():
    config = dict(lifetimes=1, windows_per_lifetime=2, inner_steps=10,
                  inner_length=15, meta_streams=32, query_length=32)
    rows = [dict(lifetime=0, window=i, steps=count) for i, count in enumerate((5824, 5780))]
    summary = dict(lifetimes=1, meta_updates=2, inner_updates=20,
                   physical_steps=11604, history=rows)
    assert discovery_move_schedule(config, summary) == [5824, 5780]
    with pytest.raises(ValueError, match="move total"):
        discovery_move_schedule(config, dict(summary, physical_steps=11603))
    with pytest.raises(ValueError, match="round"):
        discovery_move_schedule(config, dict(summary, history=rows[::-1]))


def test_move_budget_counts_terminal_resets_and_can_stop_one_stream():
    env, agent = build({"agent_learning_rate": .0003}, 2, hybrid=False)
    key, state = make_lifetime(env, agent, 8)(jax.random.PRNGKey(7))
    # Stream zero must first reset. Stream one can immediately make a physical move.
    es = state.env_state
    es = es._replace(base=es.base._replace(last=es.last.at[0].set(True)))
    finish = finish_collection(env, agent, None)
    for budget, expected in ((0, [0, 0]), (1, [0, 1]), (2, [1, 1]), (3, [1, 2])):
        _, _, final, _, _ = finish(state.learner.params, key, state.actor, es,
                                   state.timestep, state.reward_memory, budget)
        np.testing.assert_array_equal(final.steps, expected)


def test_randomized_task_uses_training_layouts_and_separate_validation():
    from diagnostics.env import boards_for

    training, validation, boxes = boards_for("randomized_two")
    env, _ = build(dict(agent_learning_rate=.0003, task="randomized_two"), 32, hybrid=True)
    assert boxes == 2
    assert training[0].shape[0] == 256
    assert validation[0].shape[0] == 128
    np.testing.assert_array_equal(env.levels.fixed, training[0])
    train_walls = {board.tobytes() for board in training[0] == 1}
    validation_walls = {board.tobytes() for board in validation[0] == 1}
    assert train_walls.isdisjoint(validation_walls)
    state, _ = env.reset(jax.random.PRNGKey(11))
    assert len({board.tobytes() for board in np.asarray(state.board.fixed_grid)}) > 1
