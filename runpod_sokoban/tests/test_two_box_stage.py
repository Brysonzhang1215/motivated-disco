import importlib
from pathlib import Path
import disco_experiments
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official
from jumanji.environments.routing.sokoban.env import Sokoban
from disco_experiments.agents import load_disco103,weight_sha256
from disco_experiments.sokoban_env import make_env,DiscoSokoban
from disco_experiments.two_box_data import prepare
from disco_experiments.sokoban_train import build_agent
from disco_experiments.release_train import collect_fn


def test_every_two_box_puzzle_is_solved_by_its_validation_oracle():
    data,manifest=prepare()
    walls=[]
    with np.load('data/two_box/levels.npz') as archive:
        for split,(fixed,variable) in data.items():
            assert np.all((fixed==2).sum((1,2))==2)
            assert np.all((variable==4).sum((1,2))==2)
            assert np.all((variable==3).sum((1,2))==1)
            assert not np.any((fixed==2)&(variable==4))
            walls.extend((x==1).tobytes() for x in fixed)
            env=make_env((fixed,variable),len(fixed),eval_mode=True,num_boxes=2,frame_stack=4)
            state,_=env.reset_ids(jax.random.PRNGKey(0),jnp.arange(len(fixed)))
            actions=jnp.maximum(jnp.array(archive[split+'_oracle_actions'].T),0)
            state,_=jax.jit(lambda s:jax.lax.scan(lambda s,a:(env.step(s,a)[0],None),s,actions))(state)
            np.testing.assert_array_equal(state.solves,np.ones(len(fixed)))
            assert np.all(np.asarray(state.steps)<=archive[split+'_oracle_lengths'])
    assert len(walls)==len(set(walls))==384
    assert manifest['num_boxes']==2


def test_two_box_completion_bonus_and_unchanged_four_box_default():
    fixed=np.zeros((1,10,10),np.uint8);fixed[:,[0,-1],:]=1;fixed[:,:,[0,-1]]=1
    variable=np.zeros_like(fixed)
    fixed[0,2,2]=2;variable[0,2,2]=4
    fixed[0,5,6]=2;variable[0,5,5]=4;variable[0,5,4]=3
    env=make_env((fixed,variable),1,num_boxes=2)
    state,_=env.reset(jax.random.PRNGKey(0))
    state,ts=jax.jit(env.step)(state,jnp.array([1],jnp.int32))
    assert int(ts.step_type[0])==2 and int(state.solves[0])==1
    np.testing.assert_allclose(ts.reward,[10.9],rtol=1e-6)
    state,ts=jax.jit(env.step)(state,jnp.array([1],jnp.int32))
    assert int(ts.step_type[0])==0 and int(state.steps[0])==1 and int(state.solves[0])==1
    assert type(DiscoSokoban((fixed,variable),1).core) is Sokoban


def test_full_release_heads_rule_and_native_source_are_retained():
    data,_=prepare();env=make_env(data['train'],2,num_boxes=2,frame_stack=4)
    agent=build_agent(env,{'learning_rate':.0003})
    assert agent.settings.to_dict()==official.get_settings_disco().to_dict()
    learner=jax.jit(agent.initial_learner_state)(jax.random.PRNGKey(0))
    actor=agent.initial_actor_state(jax.random.PRNGKey(1));state,ts=env.reset(jax.random.PRNGKey(2))
    _,_,_,rollout,_,_=collect_fn(env,agent,2)(learner.params,actor,state,ts,jax.random.PRNGKey(3))
    assert {k:v.shape[2:] for k,v in rollout.agent_outs.items()}==dict(logits=(4,),y=(600,),z=(4,600),q=(4,601),aux_pi=(4,4))
    eta=load_disco103();expected,_=jax.eval_shape(agent.update_rule.init_params,jax.random.PRNGKey(0))
    assert jax.tree.structure(eta)==jax.tree.structure(expected)
    assert all(a.shape==b.shape for a,b in zip(jax.tree.leaves(eta),jax.tree.leaves(expected)))
    assert weight_sha256()=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
    installed=Path(importlib.import_module('disco_rl').__file__).parent
    for source in Path('vendor/disco_rl/disco_rl').rglob('*.py'):
        assert source.read_bytes()==(installed/source.relative_to('vendor/disco_rl/disco_rl')).read_bytes()
