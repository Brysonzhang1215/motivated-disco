import jax
import numpy as np

from diagnostics.env import boards_for
from disco_experiments.intrinsic_experiment import build, evaluation_fns


def test_one_box_layouts_keep_randomized_walls_and_starts():
    one_train, one_valid, count = boards_for("randomized_one")
    two_train, two_valid, _ = boards_for("randomized_two")
    assert count == 1
    for one, two, size in ((one_train, two_train, 256), (one_valid, two_valid, 128)):
        assert one[0].shape == (size, 10, 10)
        np.testing.assert_array_equal(one[0] == 1, two[0] == 1)
        np.testing.assert_array_equal(one[1] == 3, two[1] == 3)
        np.testing.assert_array_equal((one[0] == 2).sum((1, 2)), np.ones(size))
        np.testing.assert_array_equal((one[1] == 4).sum((1, 2)), np.ones(size))
        assert not np.any((one[0] == 2) & (one[1] == 4))
    assert {b.tobytes() for b in one_train[0] == 1}.isdisjoint(
        {b.tobytes() for b in one_valid[0] == 1})


def test_one_box_evaluation_uses_one_box_validation(monkeypatch):
    from disco_experiments import intrinsic_experiment
    seen = []
    def inspect(boards, n, policy, **kwargs):
        seen.append((boards, n))
        return None
    monkeypatch.setattr(intrinsic_experiment, "evaluator", inspect)
    evaluation_fns(None, 128, "randomized_one")
    assert [n for _, n in seen] == [1, 1]
    assert [len(b[0]) for b, _ in seen] == [256, 128]
    for boards, _ in seen:
        assert np.all((boards[1] == 4).sum((1, 2)) == 1)


def test_one_box_keeps_released_agent_architecture():
    config = dict(agent_learning_rate=.0003)
    one_env, one_agent = build(dict(config, task="randomized_one"), 2, hybrid=False)
    two_env, two_agent = build(dict(config, task="randomized_two"), 2, hybrid=False)
    assert one_env.single_observation_spec() == two_env.single_observation_spec()
    assert type(one_agent.update_rule) is type(two_agent.update_rule)
    key = jax.random.PRNGKey(0)
    one = jax.jit(one_agent.initial_learner_state)(key)
    two = jax.jit(two_agent.initial_learner_state)(key)
    assert jax.tree.structure(one) == jax.tree.structure(two)
    jax.tree.map(np.testing.assert_array_equal, one, two)
    state, _ = one_env.reset(jax.random.PRNGKey(17))
    assert np.all((np.asarray(state.board.variable_grid) == 4).sum((1, 2)) == 1)
