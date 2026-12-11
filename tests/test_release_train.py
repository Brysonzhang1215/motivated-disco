import disco_experiments
import pickle
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types
from disco_rl import agent as official
from disco_experiments.release_train import Replay, build, collect_fn, evaluator


def test_replay_preserves_complete_paired_trajectories_and_rng():
    def rollout(offset):
        x=jnp.arange(15).reshape(5,3)+offset
        return types.ActorRollout(observations=x[...,None],actions=x,rewards=x,
            discounts=jnp.ones_like(x),agent_outs={'logits':x[...,None]},states={},logits=x[...,None])
    replay=Replay(4,17)
    replay.add(rollout(0))
    replay.add(rollout(100))
    batch=replay.sample(32)
    assert batch.rewards.shape==(5,32)
    # Each sampled column is one unmodified trajectory, never mixed times.
    allowed=[np.asarray(rollout(100).rewards[:,i]) for i in range(3)]+[np.asarray(rollout(0).rewards[:,2])]
    for col in np.asarray(batch.rewards).T:
        assert any(np.array_equal(col,a) for a in allowed)
    restored=pickle.loads(pickle.dumps(replay))
    np.testing.assert_array_equal(replay.sample(8).rewards,restored.sample(8).rewards)


def test_full_release_architecture_and_gap_free_collector():
    config={'actor_streams':2,'learning_rate':.01}
    task={'rows':8,'columns':8}
    env,agent=build(task,config)
    expected=official.get_settings_disco()
    expected.learning_rate=.01
    assert agent.settings.to_dict()==expected.to_dict()
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    actor=agent.initial_actor_state(jax.random.PRNGKey(1))
    es,ts=env.reset(jax.random.PRNGKey(2))
    collect=collect_fn(env,agent,28)
    actor,es,ts,rollout,rewards,endings=collect(learner.params,actor,es,ts,jax.random.PRNGKey(3))
    assert rollout.rewards.shape==(29,2)
    assert rollout.agent_outs['y'].shape==(29,2,600)
    assert rollout.agent_outs['z'].shape==(29,2,3,600)
    assert rollout.agent_outs['q'].shape==(29,2,3,601)
    assert rollout.agent_outs['aux_pi'].shape==(29,2,3,3)
    assert int((np.asarray(endings)==2).sum())==8
    np.testing.assert_array_equal(rollout.rewards[1:],rewards)
    _,_,_,second,_,_=collect(learner.params,actor,es,ts,jax.random.PRNGKey(4))
    np.testing.assert_array_equal(rollout.observations[-1],second.observations[0])
    np.testing.assert_array_equal(rollout.discounts[-1],second.discounts[0])
