import pickle
import disco_experiments
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.agents import load_disco103
from disco_experiments.compact_replay import CompactReplay
from disco_experiments.release_train import Replay,collect_fn
from disco_experiments.sokoban_env import make_env,prepare_data
from disco_experiments.sokoban_train import build_agent,replay_batch


def test_lossless_replay_and_identical_full_disco_updates():
    data,_=prepare_data('data/boxoban')
    env=make_env(data['train'],2,frame_stack=4)
    agent=build_agent(env,{'learning_rate':.0003})
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    actor=agent.initial_actor_state(jax.random.PRNGKey(1))
    es,ts=env.reset(jax.random.PRNGKey(2))
    # Include a true timeout and reset to check frame packing at boundaries.
    es=es._replace(base=es.base._replace(board=es.base.board.replace(step_count=jnp.array([119,119],jnp.int32))))
    _,_,_,rollout,_,_=collect_fn(env,agent,4)(learner.params,actor,es,ts,jax.random.PRNGKey(3))
    full=Replay(4,9);compact=CompactReplay(4,9)
    full.add(rollout);compact.add(rollout)
    full.add(rollout);compact.add(rollout)
    a=full.sample(4);b=compact.sample(4)
    for x,y in [(a.observations,b.observations),(a.actions,b.actions),
                (a.rewards,b.rewards),(a.discounts,b.discounts),(a.logits,b.logits)]:
        for xx,yy in zip(jax.tree.leaves(x),jax.tree.leaves(y)):
            np.testing.assert_array_equal(xx,yy)
    restored=pickle.loads(pickle.dumps(compact))
    np.testing.assert_array_equal(compact.sample(4).observations['observation'],restored.sample(4).observations['observation'])
    full_bytes=sum(x.nbytes for x in jax.tree.leaves(full.data))
    assert compact.allocated_bytes<full_bytes/20
    eta=load_disco103()
    @jax.jit
    def update(learner,batch,key):
        learner,_,logs=agent.learner_step(rng=key,rollout=batch,learner_state=learner,
            agent_net_state=actor,update_rule_params=eta,is_meta_training=False)
        return learner,logs['total_loss']
    original=reduced=learner
    # Check persistent meta-memory and target/optimiser state, not just a loss.
    for step in range(3):
        key=jax.random.PRNGKey(10+step)
        original,loss_a=update(original,a,key)
        reduced,loss_b=update(reduced,b,key)
        for x,y in zip(jax.tree.leaves(original),jax.tree.leaves(reduced)):
            np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-6)
        np.testing.assert_allclose(loss_a,loss_b,atol=1e-7,rtol=1e-6)


def test_compact_fresh_mixture_preserves_old_behaviour_logits():
    data,_=prepare_data('data/boxoban')
    env=make_env(data['train'],2,frame_stack=4)
    agent=build_agent(env,{'learning_rate':.0003})
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    actor=agent.initial_actor_state(jax.random.PRNGKey(1))
    es,ts=env.reset(jax.random.PRNGKey(2))
    _,_,_,rollout,_,_=collect_fn(env,agent,2)(learner.params,actor,es,ts,jax.random.PRNGKey(3))
    replay=CompactReplay(16,1);replay.add(rollout);replay.add(rollout)
    restored=pickle.loads(pickle.dumps(replay))
    np.testing.assert_array_equal(replay.sample(4).logits,restored.sample(4).logits)
    batch=replay_batch(replay,rollout,dict(actor_streams=2,replay_batch=6,fresh_trajectories=2,compact_replay=True))
    assert batch.rewards.shape==(3,6) and set(batch.agent_outs)=={'logits'}
    np.testing.assert_array_equal(batch.observations['observation'][:,:2],rollout.observations['observation'])
