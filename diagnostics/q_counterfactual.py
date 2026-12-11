"""Paired frozen-checkpoint interventions on Q inputs to official Disco103.

No environment steps, optimizer calls or gradients. Every intervention starts
from the SAME checkpoint meta-state and rollout; returned state is discarded.
Only online and target q logits are overridden. Online/target pi,y,z outputs,
behaviour mu, actions (including successor actions), observations, rewards,
terminal flags and pretrained meta-network parameters remain unchanged.
This measures input sensitivity; it cannot establish that a training fix works.
"""
import argparse
import functools
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import rlax
from disco_rl import agent as official, types
from disco_rl.value_fns import value_utils
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import save
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.q_trajectories import cases, load_learner, load_probe_batch, target_probe

MODES = ('native', 'roundtrip', 'clip', 'zero', 'plus40')
decode_q = jax.vmap(functools.partial(value_utils.get_values_from_net_outs,
    categorical_value=True, max_abs_value=300., nonlinear_transform=True),
    in_axes=2, out_axes=2)


def intervene_q(logits, mode):
    """Decode each head independently; reencode raw values via official helpers."""
    raw = decode_q(logits)
    changed = jax.lax.switch(mode, (
        lambda x: x, lambda x: x, lambda x: jnp.clip(x, 0., 10.),
        lambda x: jnp.zeros_like(x), lambda x: x + 40.), raw)
    probabilities = value_utils.scalar_to_categorical_value(
        601, rlax.SIGNED_HYPERBOLIC_PAIR[0](changed), 300.)
    encoded = jnp.log(jnp.maximum(probabilities, 1e-30))
    return jax.lax.cond(mode == 0, lambda _: logits, lambda _: encoded, None)


def counterfactual_probe(agent, eta):
    def probe(learner, rollout, rng, mode):
        original, _ = agent.unroll_net(learner.params, {}, rollout)
        # Fresh dict/dataclass for every invocation: official unroll_meta_net
        # mutates rollout.extra_from_rule and emits updated state we discard.
        outputs = {**original, 'q': intervene_q(original['q'], mode)}
        inputs = types.UpdateRuleInputs(observations=rollout.observations,
            actions=rollout.actions, rewards=rollout.rewards[1:],
            is_terminal=rollout.discounts[1:] == 0,
            behaviour_agent_out=rollout.agent_outs, agent_out=outputs, value_out=None)

        def target_unroll(*args, **kwargs):
            target, state = agent._network.unroll(*args, **kwargs)
            return {**target, 'q': intervene_q(target['q'], mode)}, state

        meta, _ = agent.update_rule.unroll_meta_net(meta_params=eta,
            params=learner.params, state={}, meta_state=learner.meta_state,
            rollout=inputs, hyper_params=agent.settings.hyper_params.to_dict(),
            unroll_policy_fn=target_unroll, rng=rng, axis_name=None)
        pi = jax.nn.softmax(original['logits'][:-1])
        phat = jax.nn.softmax(meta['pi'])
        selected = lambda x: jnp.take_along_axis(x, rollout.actions[:-1, ..., None], -1)[..., 0]
        p = selected(pi); p_hat = selected(phat)
        entropy = lambda p: -(p*jnp.log(jnp.maximum(p, 1e-30))).sum(-1)
        q = decode_q(outputs['q'])[:-1]
        target_q = decode_q(meta['target_out']['q'])[:-1]
        return dict(q_raw=q, target_q_raw=target_q, pi=pi, pi_hat=phat,
            pi_hat_logits=meta['pi'], adv=meta['adv'], normalized_adv=meta['normalized_adv'],
            q_target=meta['q_target'], q_td=meta['q_td'],
            qv_adv=meta['qv_adv'][:-1], normalized_qv_adv=meta['normalized_qv_adv'][:-1],
            selected_probability=p, selected_target_probability=p_hat,
            selected_target_logp_lift=jnp.log(jnp.maximum(p_hat,1e-30))-jnp.log(jnp.maximum(p,1e-30)),
            target_policy_entropy=entropy(phat), policy_entropy=entropy(pi),
            target_policy_kl=(pi*(jnp.log(jnp.maximum(pi,1e-30))-jnp.log(jnp.maximum(phat,1e-30)))).sum(-1),
            target_y_entropy=entropy(jax.nn.softmax(meta['y'])),
            target_z_entropy=entropy(jax.nn.softmax(meta['z'])),
            actions=rollout.actions[:-1], rewards=rollout.rewards[1:],
            done=rollout.discounts[1:] == 0, valid=rollout.discounts[:-1] > 0)
    return jax.jit(probe)


def stats(x):
    x = np.asarray(x, np.float64)
    if not x.size: return None
    assert np.isfinite(x).all()
    return dict(n=int(x.size), mean=float(x.mean()), sd=float(x.std()),
        min=float(x.min()), max=float(x.max()))


def summarize(result, native):
    valid = np.asarray(native['valid'], bool)
    solve = valid & native['done'] & (native['rewards'] > 0.)
    timeout = valid & native['done'] & (native['rewards'] == 0.)
    fields = ('adv', 'normalized_adv', 'q_target', 'selected_target_probability',
        'selected_target_logp_lift', 'target_policy_entropy', 'target_policy_kl')
    summary = {}
    for group, mask in (('all_valid', valid), ('solving_actions', solve), ('timeout_actions', timeout)):
        report = dict(transitions=int(mask.sum()))
        for field in fields:
            report[field] = stats(result[field][mask])
            delta = result[field]-native[field]
            report[field+'_paired_delta'] = stats(delta[mask])
        if mask.any():
            p = result['selected_target_probability'][mask]
            original_p = native['selected_probability'][mask]
            report['fraction_target_increases_taken_probability'] = float((p > original_p).mean())
            report['fraction_negative_advantage'] = float((result['adv'][mask] < 0.).mean())
        summary[group] = report
    differences = {}
    for field in ('q_raw','target_q_raw','pi_hat','adv','normalized_adv','q_target','qv_adv'):
        delta = np.asarray(result[field], np.float64)-np.asarray(native[field], np.float64)
        differences[field] = dict(mean_absolute=float(np.abs(delta).mean()),
            maximum_absolute=float(np.abs(delta).max()))
    summary['native_paired_differences_all_positions'] = differences
    return summary


def run(out='results/q_audit', checkpoint_root='/workspace/disco-replay-staleness/results/replay_staleness',
        selected_cases=None, seeds=(0,1,2)):
    eta = load_disco103(); weights_hash = weight_sha256(); runners = {}; reports = []
    requested = cases(checkpoint_root, seeds)
    if selected_cases:
        requested = [c for c in requested if c['stage'] in selected_cases or c['name'] in selected_cases]
        assert requested, selected_cases
    for case in requested:
        folder = Path(out)/case['name']
        batches = [p for p in (folder/'sample_batch.npz', folder/'sample_success_batch.npz') if p.exists()]
        if not batches:
            reports.append(dict(case=case, status='missing_saved_probe_batches')); continue
        if case['task'] not in runners:
            train, validation, n = boards_for(case['task'])
            boards = validation if case['task']=='randomized_two' else train
            env = DiagnosticEnv(boards,64,num_boxes=n,reward_mode='sparse',reset_mode='explicit')
            agent = build_agent(env, {'learning_rate':.0003})
            assert agent.settings.to_dict() == official.get_settings_disco().to_dict()
            runners[case['task']] = (agent,counterfactual_probe(agent,eta),target_probe(agent,eta))
        agent, probe, native_reference = runners[case['task']]
        learner, provenance = load_learner(case,agent)
        for path in batches:
            batch = jax.device_put(load_probe_batch(path))
            assert batch.actions.shape == (29,64)
            rng = jax.random.PRNGKey(957000+case['seed'])
            outputs = {}
            for mode, name in enumerate(MODES):
                result = jax.device_get(probe(learner,batch,rng,jnp.asarray(mode,jnp.int32)))
                assert all(np.isfinite(x).all() for x in result.values())
                outputs[name] = result
            native = outputs['native']
            reference = jax.device_get(native_reference(learner,batch,rng))
            for field in ('q_raw','target_q_raw','pi_hat','adv','q_target','normalized_adv'):
                np.testing.assert_allclose(native[field],reference[field],rtol=2e-5,atol=1e-4,
                    err_msg='Native wrapper differs from independent unmodified target_probe: '+field)
            for name, result in outputs.items():
                np.testing.assert_array_equal(result['pi'],native['pi'])
                np.testing.assert_array_equal(result['actions'],native['actions'])
                np.testing.assert_array_equal(result['rewards'],native['rewards'])
                np.testing.assert_array_equal(result['done'],native['done'])
            report = dict(case=case,provenance=provenance,batch_path=str(path),
                batch_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                weights_sha256=weights_hash, optimizer_steps_taken=0, environment_steps_taken=0,
                native_matches_unmodified_target_probe=True,
                intervention='Only online and target q logits; both decoded independently in raw units then reencoded with official signed-hyperbolic and2-hot helpers',
                meta_state_handling='Identical saved checkpoint state at every call; returned states discarded',
                unchanged='Online/target pi,y,z head predictions, behaviour mu, actions including successor actions, observations, rewards, terminals, learned rule and all parameters',
                limitation='Frozen input sensitivity is not evidence of improved learning or a validated training fix',
                modes={name:summarize(result,native) for name,result in outputs.items()})
            stem='counterfactual_'+path.stem
            save(folder/(stem+'.json'),report)
            arrays={name+'__'+field:array for name,result in outputs.items() for field,array in result.items()}
            np.savez_compressed(folder/(stem+'.npz'),**arrays)
            reports.append(report)
            print('Q_COUNTERFACTUAL',case['name'],path.name,
                'solving_actions',report['modes']['native']['solving_actions']['transitions'],
                'roundtrip_pi_maxdiff',report['modes']['roundtrip']['native_paired_differences_all_positions']['pi_hat']['maximum_absolute'],flush=True)
            assert weight_sha256() == weights_hash
    save(Path(out)/'counterfactual_summary.json',reports)
    return reports


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='results/q_audit')
    parser.add_argument('--checkpoint-root',default='/workspace/disco-replay-staleness/results/replay_staleness')
    parser.add_argument('--cases',nargs='+');parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    args=parser.parse_args();run(args.out,args.checkpoint_root,args.cases,args.seeds)
