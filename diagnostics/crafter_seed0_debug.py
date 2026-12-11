"""Read-only probes of frozen Disco rules and native Crafter evaluation order."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
import pickle
from pathlib import Path

import crafter
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types

from disco_experiments.agents import load_disco103
from disco_experiments.crafter_native import actor_fn, collect, normalized, pack, score
from disco_experiments.crafter_pilot import atomic, build, digest, model_for, restore, world_group
from disco_experiments.crafter_transfer import heldout, Replay
from disco_experiments.intrinsic import learning_rollout, zero_memory


# Spawned world workers import this script as the main module. This local
# intervention is enabled only for the explicitly labeled diagnostic process.
if os.environ.get('CRAFTER_DEBUG_CREATURE_ORDER') == 'position':
    native_balance = crafter.Env._balance_object

    def balance_in_position_order(self, chunk, objects, *args, **kwargs):
        ordered = sorted(objects, key=lambda o: (int(o.pos[0]), int(o.pos[1])))
        return native_balance(self, chunk, ordered, *args, **kwargs)

    crafter.Env._balance_object = balance_in_position_order


def ordering_check(config, comparison):
    folder = comparison / 'baseline' / 'seed-0'
    params = restore(folder / 'policy.pkl')
    result = json.loads((folder / 'result.json').read_text())
    assert digest(params) == result['policy_digest']
    predict = actor_fn(build(config, False))
    repeats = []
    frame_hashes = []
    for _ in range(2):
        with ExitStack() as stack:
            worlds = world_group(stack, 2)
            worlds[0].initialize(4_000_000)
            frame_hashes.append(sha256(worlds[0].frame.tobytes()).hexdigest())
            repeats.append(heldout(params, predict, worlds, 16, seed=0))
    return dict(candidate_order=os.environ.get('CRAFTER_DEBUG_CREATURE_ORDER', 'native'),
                policy_digest=digest(params), initial_frame_hashes=frame_hashes,
                world_seeds=[e['seed'] for e in repeats[0]],
                identical_episode_records=sum(a == b for a, b in zip(*repeats, strict=True)),
                passes=[score(episodes) for episodes in repeats], episodes=repeats)


def repeat_frozen_policy(config, comparison, arm):
    folder = comparison/arm/'seed-0'
    d = json.loads((folder/'result.json').read_text())
    params = restore(folder/'policy.pkl')
    assert d['arm']==arm and d['seed']==0 and d['moves']==1_000_000
    assert d['policy_digest']==digest(params)
    assert score(d['heldout_episodes'])==d['heldout']
    predict = actor_fn(build(config,arm=='hybrid'))
    with ExitStack() as stack:
        worlds=world_group(stack,config['actor_streams'])
        episodes=heldout(params,predict,worlds,config['heldout_worlds'],seed=0)
    assert [e['seed'] for e in episodes]==[e['seed'] for e in d['heldout_episodes']]
    return dict(arm=arm,seed=0,moves=d['moves'],policy_digest=digest(params),
                first=d['heldout'],repeat=score(episodes),episodes=episodes,
                identical_episode_records=sum(a==b for a,b in zip(episodes,d['heldout_episodes'],strict=True)))


def target_function(agent, learner):
    @jax.jit
    def predict(rule, raw, key):
        rollout = normalized(raw)
        outputs, _ = agent.unroll_net(learner.params, {}, rollout)
        inputs = types.UpdateRuleInputs(observations=rollout.observations,
                actions=rollout.actions, rewards=rollout.rewards[1:],
                is_terminal=rollout.discounts[1:] == 0,
                behaviour_agent_out=rollout.agent_outs, agent_out=outputs, value_out=None)
        targets, _ = agent.update_rule.unroll_meta_net(meta_params=rule,
                params=learner.params, state={}, meta_state=learner.meta_state, rollout=inputs,
                hyper_params=agent.settings.hyper_params.to_dict(),
                unroll_policy_fn=agent._network.unroll, rng=key, axis_name=None)
        return jax.nn.softmax(targets['pi'], axis=-1)
    return predict


def total_variation(p, q):
    return np.abs(p - q).sum(axis=-1) / 2


def measure_rule_change(released, further):
    delta_sq = old_sq = 0.
    for module, leaves in released.items():
        for name, original in leaves.items():
            old = np.asarray(original, dtype=np.float64)
            new = np.asarray(further[module][name], dtype=np.float64)
            assert old.shape == new.shape
            delta_sq += np.sum(np.square(new - old))
            old_sq += np.sum(np.square(old))
    return float(np.sqrt(delta_sq/old_sq))


def learning_signals(config, comparison, hybrid_dir, further_dir):
    agents = [build(config, hybrid) for hybrid in (False, True)]
    learners = [jax.jit(a.initial_learner_state)(jax.random.PRNGKey(0)) for a in agents]
    initial_digest = digest(learners[0].params)
    assert initial_digest == digest(learners[1].params)
    baseline_result = json.loads((comparison/'baseline/seed-0/result.json').read_text())
    assert initial_digest == baseline_result['initial_digest']
    hybrid = restore(hybrid_dir/'discovery.pkl')['models']
    further = restore(further_dir/'discovery.pkl')['models']
    original = load_disco103()
    rules = dict(original=original, further=further.rule.params, hybrid=hybrid.rule.params)
    for name, ck in [('further', further_dir), ('hybrid', hybrid_dir)]:
        assert digest(rules[name]) == json.loads((ck/'discovery.json').read_text())['rule_digest']
    reward_net = model_for(agents[1], config).reward
    @jax.jit
    def relabel(raw, memory):
        return reward_net.apply(hybrid.reward.params, normalized(raw), memory)

    targets = [target_function(a,l) for a,l in zip(agents,learners,strict=True)]
    predict_actions = actor_fn(agents[0])
    native_values, generated_values, cross_tvs, constant_tvs = [], [], [], []
    metrics = {name:{k:[] for k in ['behavior_tv','zero_reward_tv','target_entropy']}
               for name in rules}
    reset_slots = replay_checks = 0
    with ExitStack() as stack:
        worlds = world_group(stack,2)
        for pair in range(4):
            for i,w in enumerate(worlds):
                w.initialize(6_000_000 + 2*pair + i)
            rng = np.random.default_rng(74_000 + pair)
            memory = zero_memory(2,config['hidden_size'])
            native_replay, hybrid_replay = (Replay(8,2,28) for _ in range(2))
            for chunk in range(16):
                lanes = collect(worlds,predict_actions,learners[0].params,rng,slots=28)
                raw = pack(lanes)
                valid = raw.discounts[:-1]
                learned, memory = relabel(raw,memory)
                learned = np.asarray(learned)
                assert np.isfinite(learned).all() and np.all(learned[~valid]==0)
                native_values.append(raw.rewards[1:][valid])
                generated_values.append(learned[valid])
                reset_slots += int((~valid).sum())
                native_replay.add(lanes,None)
                hybrid_replay.add(lanes,learned)
                for i in range(2):
                    np.testing.assert_array_equal(native_replay.data[-2+i][2][1:],raw.rewards[1:,i])
                    np.testing.assert_array_equal(hybrid_replay.data[-2+i][2][1:],learned[:,i])
                    replay_checks += 2
                clean = learning_rollout(raw,learned)
                zeros = learning_rollout(raw,np.zeros_like(learned))
                key = jax.random.PRNGKey(85_000 + 16*pair + chunk)
                behavior = np.asarray(jax.nn.softmax(raw.logits[:-1]))[valid]
                computed = {}
                for arm,rule in rules.items():
                    kind = int(arm == 'hybrid')
                    fn = targets[kind]
                    active = np.asarray(fn(rule,clean if kind else raw,key))[valid]
                    erased = np.asarray(fn(rule,zeros,key))[valid]
                    assert np.isfinite(active).all() and np.isfinite(erased).all()
                    m = metrics[arm]
                    m['behavior_tv'].append(total_variation(active,behavior))
                    m['zero_reward_tv'].append(total_variation(active,erased))
                    m['target_entropy'].append(-np.sum(active*np.log(np.maximum(active,1e-30)),axis=-1))
                    if arm=='hybrid':
                        # Keep the window mean and remove reward variation across
                        # transitions, leaving LAST-to-FIRST reset slots at zero.
                        constant=np.where(valid,learned[valid].mean(),0.).astype(np.float32)
                        constant_targets=np.asarray(fn(rule,learning_rollout(raw,constant),key))[valid]
                        constant_tvs.append(total_variation(active,constant_targets))
                    computed[arm] = active
                cross_tvs.append(total_variation(computed['original'],computed['further']))
    native = np.concatenate(native_values)
    generated = np.concatenate(generated_values)
    groups = {}
    for name,mask in [('positive',native>0),('zero',native==0),('negative',native<0)]:
        groups[name] = dict(count=int(mask.sum()),mean_generated=float(generated[mask].mean()) if mask.any() else None)
    return dict(initial_policy_digest=initial_digest,world_seed_start=6_000_000,world_seeds=8,
                trajectory_source='Untrained seed-0 behavior policy, 16 consecutive 28-slot windows per pair of worlds.',
                valid_physical_transitions=len(native),masked_reset_slots=reset_slots,
                replay_windows_checked=replay_checks,
                further_rule_relative_l2_change=measure_rule_change(original,rules['further']),
                generated=dict(mean=float(generated.mean()),sd=float(generated.std()),
                    quantiles=np.quantile(generated,[0,.05,.5,.95,1]).tolist(),
                    fraction_abs_ge_099=float(np.mean(np.abs(generated)>=.99)),
                    native_correlation=float(np.corrcoef(native,generated)[0,1]) if generated.std()>0 and native.std()>0 else None,
                    by_native_reward=groups),
                hybrid_target_tv_vs_window_mean_reward=float(np.concatenate(constant_tvs).mean()),
                original_further_target_tv=float(np.concatenate(cross_tvs).mean()),
                policy_targets={arm:{k:float(np.concatenate(v).mean()) for k,v in vals.items()} for arm,vals in metrics.items()})


class PackedReplay:
    """Read the replay arrays without reconstructing the RGB frame stacks."""


class InspectCheckpoint(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('disco_experiments.crafter_transfer','Replay'):
            return PackedReplay
        return super().find_class(module,name)


def final_replay(comparison):
    result={}
    for arm in ('baseline','further','hybrid'):
        folder=comparison/arm/'seed-0'
        with (folder/'training.pkl').open('rb') as stream:
            state=InspectCheckpoint(stream).load()
        d=json.loads((folder/'result.json').read_text())
        assert state['moves']==d['moves']==1_000_000 and state['updates']==d['updates']
        assert state['rule_hash']==d['rule_digest'] and state['generator_hash']==d['reward_digest']
        assert digest(state['learner'].params)==d['policy_digest']
        values, actions, entropy=[],[],[]
        for _,act,rew,discounts,logits in state['replay'].packed:
            mask=discounts[:-1].astype(bool)
            values.append(rew[1:][mask])
            actions.append(act[:-1][mask])
            scores=logits[:-1][mask].astype(np.float64)
            prob=np.exp(scores-scores.max(axis=-1,keepdims=True))
            prob/=prob.sum(axis=-1,keepdims=True)
            entropy.append(-np.sum(prob*np.log(np.maximum(prob,1e-30)),axis=-1))
        r=np.concatenate(values)
        counts=np.bincount(np.concatenate(actions),minlength=17)
        names=crafter.constants.actions
        assert len(names)==17
        result[arm]=dict(replay_windows=len(values),physical_transitions=len(r),reward_mean=float(r.mean()),
                         reward_sd=float(r.std()),reward_quantiles=np.quantile(r,[0,.05,.5,.95,1]).tolist(),
                         learning_reward=d['learning_reward'],negative_reward_fraction=float((r<0).mean()),
                         action_percent={name:float(100*n/len(r)) for name,n in zip(names,counts,strict=True)},
                         behavior_entropy_nats=float(np.concatenate(entropy).mean()),policy_digest=d['policy_digest'])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('probe',choices=['ordering','signals','repeat','replay'])
    p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--hybrid',type=Path,default=Path('pilot'))
    p.add_argument('--further',type=Path,default=Path('external-discovery'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=['baseline','further','hybrid'])
    args = p.parse_args()
    if jax.devices()[0].platform != 'gpu':
        raise RuntimeError('Use the Runpod project GPU for these diagnostics')
    config = json.loads(Path('configs/crafter_pilot.json').read_text())
    if args.probe=='replay':
        result=final_replay(args.comparison)
    elif args.probe=='repeat':
        if args.arm is None or os.environ.get('CRAFTER_DEBUG_CREATURE_ORDER'):
            p.error('repeat requires --arm and the native environment order')
        result=repeat_frozen_policy(config,args.comparison,args.arm)
    elif args.probe=='ordering':
        result=ordering_check(config,args.comparison)
    else:
        if os.environ.get('CRAFTER_DEBUG_CREATURE_ORDER'):
            raise ValueError('Use native creature order for learner diagnostics')
        result=learning_signals(config,args.comparison,args.hybrid,args.further)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic(args.output,result)


if __name__=='__main__':
    main()
