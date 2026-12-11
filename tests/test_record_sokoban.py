import disco_experiments
import jax
import numpy as np
from disco_experiments.record_sokoban import trajectory_recorder
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.sokoban_train import build_agent,evaluation


def test_recorder_exactly_reproduces_standard_evaluation_rng_and_scores():
    data,_=prepare_data('data/boxoban')
    boards=tuple(x[:4] for x in data['valid'])
    env=make_env(boards,4,eval_mode=True,frame_stack=4)
    agent=build_agent(env,{'learning_rate':.0003})
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    key=jax.random.PRNGKey(88000)
    recorder=trajectory_recorder(env,agent)
    evaluate=evaluation(boards,agent,frame_stack=4)
    for greedy in [False,True]:
        initial,trace,actual=recorder(learner.params,key,greedy)
        expected=evaluate(learner.params,key,int(greedy))
        for name in actual: np.testing.assert_array_equal(actual[name],expected[name])
        assert initial.shape==(4,10,10) and trace['variable_grid'].shape==(120,4,10,10)
