"""Local frozen-checkpoint Atari behavior probes; never optimize or use Runpod.

Native policy sampling uses Distrax exactly as the released actor does. The
crossed evaluation RNG matrix separates training-seed differences from the
sampling RNG used for evaluation. Action interventions are read-only behavior
controls, never changes to a checkpoint, reward, learned rule or training run.
"""
import argparse
import csv
from collections import deque
import hashlib
import json
import pickle
import platform
from pathlib import Path

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types
from diagnostics.atari_env import AtariBatch
from diagnostics.atari_train import build, save

ACTION_NAMES = ('NOOP', 'FIRE', 'RIGHT', 'LEFT', 'RIGHTFIRE', 'LEFTFIRE')
FIRE = np.array([1, 4, 5])
MOVEMENT = np.array([2, 3, 4, 5])
ADD_FIRE = np.array([1, 1, 4, 5, 4, 5], np.int32)
PROTOCOL_VERSION = 1


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def policy_functions(agent):
    def inference(params, key, observation, step_type):
        outputs, _ = agent._network.one_step(
            params, {}, {'observation': observation}, step_type == 2)
        logits = outputs['logits']
        action = distrax.Softmax(logits=logits).sample(seed=key)
        return logits, action

    def probabilities(params, observation):
        outputs, _ = agent._network.one_step(params, {},
            {'observation': observation}, jnp.zeros(observation.shape[0], bool))
        return jax.nn.softmax(outputs['logits'])

    return jax.jit(inference), jax.jit(probabilities)


def actor_parity(agent, infer, params, timestep):
    key = jax.random.PRNGKey(121314)
    result, state = jax.jit(agent.actor_step)(params, key, timestep, {})
    logits, action = infer(params, key, timestep.observation['observation'], timestep.step_type)
    assert not jax.tree.leaves(state)
    np.testing.assert_array_equal(np.asarray(result.actions), np.asarray(action))
    np.testing.assert_allclose(np.asarray(result.logits), np.asarray(logits), rtol=2e-6, atol=2e-6)
    return dict(action_exact=True,
        max_absolute_logit_error=float(np.max(np.abs(np.asarray(result.logits)-np.asarray(logits)))))


def encode_observations(observation):
    observation = np.asarray(observation, np.float32)
    encoded = np.rint(observation*np.float32(255.)).astype(np.uint8)
    np.testing.assert_array_equal(encoded.astype(np.float32)/np.float32(255.), observation)
    return encoded


def load_probe_batch(path):
    """Losslessly decode a saved native29xB Atari rollout for parent probes."""
    with np.load(path, allow_pickle=False) as data:
        observation = data['observation_bytes'].astype(np.float32)/np.float32(255.)
        logits = data['logits'].copy()
        return types.ActorRollout(observations={'observation': observation},
            actions=data['actions'].copy(), rewards=data['rewards'].copy(),
            discounts=data['discounts'].copy(), agent_outs={'logits': logits},
            states={}, logits=logits)


def save_probe_batch(path, records):
    assert len(records) == 29
    fields = {name: np.stack([r[name] for r in records]) for name in records[0]}
    np.savez_compressed(path, **fields)


def evaluate_case(params, infer, case, output, episodes=64, marginal=None,
                  collect_bank=False, bank_limit=4096, episode_cap=27000):
    """Evaluate complete first episodes and retain compact descriptive evidence."""
    output=Path(output);output.mkdir(parents=True, exist_ok=True)
    summary_path=output/'summary.json'
    if summary_path.exists():
        result=json.loads(summary_path.read_text())
        assert result['protocol_version'] == PROTOCOL_VERSION
        assert result['episodes'] == episodes and result['case'] == case
        return result
    seed_bank=list(range(3100000, 3100000+episodes))
    env=AtariBatch(batch_size=episodes, seeds=seed_bank, eval_mode=True, episode_cap=episode_cap)
    rng_id=case['policy_rng'];key=jax.random.PRNGKey(73000+rng_id)
    numpy_rng=np.random.default_rng(83000+rng_id)
    action_counts=np.zeros((episodes, 6), np.int64)
    pi_sums=np.zeros((episodes, 6), np.float64)
    execution_pi_sums=np.zeros((episodes, 6), np.float64)
    entropy_sums=np.zeros(episodes, np.float64)
    max_probability_sums=np.zeros(episodes, np.float64)
    records=[];rolling_records=deque(maxlen=29);reward_window=None
    banks=[];bank_streams=[];bank_times=[];bank_size=0
    trace_actions=[];trace_rewards=[];trace_active=[]
    parity=None
    try:
        for time in range(episode_cap):
            active=~env.last.copy()
            kind=case['kind'];mode=case.get('mode', 'native')
            if kind in ('random', 'always_fire'):
                if kind == 'random':
                    probabilities=np.full((episodes, 6), 1./6., np.float32)
                    actions=numpy_rng.integers(6, size=episodes, dtype=np.int32)
                else:
                    probabilities=np.zeros((episodes, 6), np.float32);probabilities[:, 1]=1.
                    actions=np.ones(episodes, np.int32)
                logits=np.log(np.maximum(probabilities, 1e-30))
            else:
                key, action_key=jax.random.split(key)
                if time == 0:
                    # The original actor is separately checked, rather than
                    # validating this sampler against a duplicate implementation.
                    parity=actor_parity(infer.agent, infer, params, env.ts)
                logits, native_actions=infer(params, action_key,
                    env.ts.observation['observation'], env.ts.step_type)
                logits=np.asarray(logits);native_actions=np.asarray(native_actions, np.int32)
                logp=logits-logits.max(-1, keepdims=True)
                probabilities=np.exp(logp);probabilities/=probabilities.sum(-1, keepdims=True)
                actions=native_actions
                if mode == 'force_fire':actions=ADD_FIRE[actions]
                elif mode == 'action_histogram':
                    assert marginal is not None
                    actions=numpy_rng.choice(6, size=episodes, p=marginal).astype(np.int32)
            execution_pi=probabilities
            if mode == 'force_fire':
                execution_pi=np.zeros_like(probabilities)
                for source,destination in enumerate(ADD_FIRE):execution_pi[:, destination]+=probabilities[:, source]
            elif mode == 'action_histogram':execution_pi=np.broadcast_to(marginal, probabilities.shape)
            if kind not in ('random', 'always_fire') and mode == 'native':
                record=dict(observation_bytes=encode_observations(env.ts.observation['observation']),
                    actions=actions.copy(), rewards=np.asarray(env.ts.reward, np.float32),
                    discounts=(env.ts.step_type != 2), logits=logits.copy())
                if time < 29:records.append(record)
                rolling_records.append(record)
                if reward_window is None and len(rolling_records)==29:
                    past=list(rolling_records)
                    incoming=np.stack([r['rewards'] for r in past])[1:]
                    origins=np.stack([r['discounts'] for r in past])[:-1]
                    if np.any((incoming>0)&origins):
                        save_probe_batch(output/'native_reward_batch.npz',past)
                        reward_window=dict(first_origin_time=time-28,
                            valid_positive_reward_transitions=int(((incoming>0)&origins).sum()),
                            all_origin_states_valid=bool(origins.all()))
            if collect_bank and time % 16 == 0 and bank_size < bank_limit:
                selected=np.flatnonzero(active)[:min(8, bank_limit-bank_size)]
                if len(selected):
                    banks.append(encode_observations(env.ts.observation['observation'][selected]))
                    bank_streams.extend(selected.tolist());bank_times.extend([time]*len(selected));bank_size+=len(selected)
            for stream in np.flatnonzero(active):action_counts[stream, actions[stream]]+=1
            pi_sums+=probabilities*active[:, None]
            execution_pi_sums+=execution_pi*active[:, None]
            entropy_sums+=(-probabilities*np.log(np.maximum(probabilities, 1e-30))).sum(-1)*active
            max_probability_sums+=probabilities.max(-1)*active
            trace_actions.append(actions.copy());trace_active.append(active)
            env.step(actions)
            trace_rewards.append(np.asarray(env.ts.reward, np.float32).copy())
            if env.last.all():break
        assert env.last.all(), 'All first episodes must reach a real terminal/cap'
        lengths=env.lengths().astype(np.int64)
        np.testing.assert_array_equal(action_counts.sum(-1), lengths)
        denominator=int(lengths.sum());counts=action_counts.sum(0)
        executed_marginal=counts/max(denominator, 1)
        episode_rows=[]
        for stream in range(episodes):
            length=int(lengths[stream]);hist=action_counts[stream]/max(length, 1)
            episode_rows.append(dict(episode=stream, emulator_seed=seed_bank[stream],
                external_return=float(env.scores()[stream]), agent_decisions=length,
                emulator_frames=int(env.completed_frames[stream]),
                truncated=bool(env.truncated[stream]),
                fire_fraction=float(hist[FIRE].sum()),movement_fraction=float(hist[MOVEMENT].sum()),
                left_fraction=float(hist[[3,5]].sum()),right_fraction=float(hist[[2,4]].sum()),
                mean_native_policy_entropy=float(entropy_sums[stream]/max(length, 1)),
                native_mean_probabilities=(pi_sums[stream]/max(length, 1)).tolist(),
                action_counts=action_counts[stream].tolist()))
        result=dict(protocol_version=PROTOCOL_VERSION, case=case, episodes=episodes,
            emulator_seeds=seed_bank, action_names=ACTION_NAMES, optimizer_steps_taken=0,
            mean_return=float(env.scores().mean()),median_return=float(np.median(env.scores())),
            std_return=float(env.scores().std(ddof=1)),returns=env.scores().astype(float).tolist(),
            lengths=lengths.tolist(),mean_episode_length=float(lengths.mean()),
            actual_agent_decisions=int(env.steps), actual_emulator_frames=int(env.frames),
            truncated_episodes=int(env.truncated.sum()),
            action_counts=counts.tolist(), action_fractions=executed_marginal.tolist(),
            mean_native_probabilities=(pi_sums.sum(0)/denominator).tolist(),
            mean_execution_probabilities=(execution_pi_sums.sum(0)/denominator).tolist(),
            fire_fraction=float(executed_marginal[FIRE].sum()),
            movement_fraction=float(executed_marginal[MOVEMENT].sum()),
            left_fraction=float(executed_marginal[[3,5]].sum()),
            right_fraction=float(executed_marginal[[2,4]].sum()),
            mean_native_policy_entropy=float(entropy_sums.sum()/denominator),
            mean_native_max_action_probability=float(max_probability_sums.sum()/denominator),
            reward_per_1000_decisions=float(env.scores().sum()/denominator*1000),
            actor_parity=parity, observation_bank_size=bank_size,
            first_reward_window=reward_window,
            bank_sampling='Every16 decisions, first8 active streams, capped4096; descriptive, correlated states',
            behavior_intervention=mode != 'native',
            no_training_note='Frozen inference only; temporary actions may be intervened, never parameters, meta-state, rewards or checkpoints')
        if len(records) == 29:
            save_probe_batch(output/'native_batch.npz', records)
            result['native_batch_all_first_28_origins_valid']=bool(np.stack([r['discounts'] for r in records])[:-1].all())
            result['native_batch_observation_semantics']='Evaluation adapter, full first29 actor records; no resets before28 when flagtrue'
        if banks:
            np.savez_compressed(output/'observation_bank.npz', observation_bytes=np.concatenate(banks),
                episode=np.asarray(bank_streams, np.int32),time=np.asarray(bank_times, np.int32))
        np.savez_compressed(output/'episode_trace.npz',actions=np.stack(trace_actions),
            rewards=np.stack(trace_rewards),active=np.stack(trace_active))
        save(output/'episodes.json', episode_rows)
        with (output/'episodes.csv').open('w', newline='') as handle:
            writer=csv.DictWriter(handle, fieldnames=list(episode_rows[0]));writer.writeheader();writer.writerows(episode_rows)
        save(summary_path,result)
        print('ATARI_FROZEN',case['label'],'score',round(result['mean_return'],3),
            'fire',round(result['fire_fraction'],4),'move',round(result['movement_fraction'],4),flush=True)
        return result
    finally:env.close()


def shared_state_probe(params_by_seed, probability_fn, out, episodes, seeds):
    banks=[];labels=[]
    for seed in seeds:
        name=f'trained_seed{seed}__rng{seed}'
        path=Path(out)/name/'observation_bank.npz'
        with np.load(path, allow_pickle=False) as data:bank=data['observation_bytes'].copy()
        banks.append(bank);labels.append(np.full(len(bank),seed,np.int32))
    common_count=min(map(len,banks));selection_rng=np.random.default_rng(92841)
    selected=[selection_rng.choice(len(bank), common_count, replace=False) for bank in banks]
    observation=np.concatenate([bank[idx] for bank,idx in zip(banks,selected)])
    sources=np.concatenate([label[idx] for label,idx in zip(labels,selected)])
    np.savez_compressed(Path(out)/'shared_observation_bank.npz',observation_bytes=observation,source_training_seed=sources)
    rows=[];all_probabilities={}
    values=observation.astype(np.float32)/np.float32(255.)
    for seed, params in params_by_seed.items():
        chunks=[np.asarray(probability_fn(params, values[start:start+256])) for start in range(0,len(values),256)]
        probabilities=np.concatenate(chunks);mean=probabilities.mean(0)
        entropy=-(probabilities*np.log(np.maximum(probabilities,1e-30))).sum(-1)
        marginal_entropy=float(-(mean*np.log(np.maximum(mean,1e-30))).sum())
        state_kl=float(np.mean(np.sum(probabilities*(np.log(np.maximum(probabilities,1e-30))-np.log(np.maximum(mean,1e-30))),-1)))
        rows.append(dict(training_seed=seed,observations=len(values),mean_probabilities=mean.tolist(),
            probability_sd_over_states=probabilities.std(0).tolist(),
            greedy_action_fractions=(np.bincount(probabilities.argmax(-1),minlength=6)/len(values)).tolist(),
            mean_policy_entropy=float(entropy.mean()),marginal_action_entropy=marginal_entropy,
            mean_policy_kl_to_marginal=state_kl,
            mean_fire_probability=float(probabilities[:,FIRE].sum(-1).mean()),
            fire_probability_p05_p95=np.quantile(probabilities[:,FIRE].sum(-1),[.05,.95]).tolist(),
            caution='Same bank acrosspolicies, balanced sampledsourceoccupancy; variation measures dependence on these inputs, not causal task understanding'))
        all_probabilities[f'seed{seed}']=probabilities
    np.savez_compressed(Path(out)/'shared_state_probabilities.npz',**all_probabilities)
    save(Path(out)/'state_sensitivity.json',rows)
    return rows


def run(out='results/atari_investigation/frozen',checkpoint_root='results/atari',
        episodes=64,seeds=(0,1,2),rngs=(0,1,2),skip_interventions=False,only_native=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    probe_env=AtariBatch(batch_size=episodes,seeds=list(range(3100000,3100000+episodes)),eval_mode=True)
    agent=build(probe_env);infer,probability_fn=policy_functions(agent)
    # Attach only static Python metadata; this attribute is never a JAX argument.
    infer.agent=agent
    probe_env.close()
    params_by_seed={};checkpoint_hashes={};reports=[];native={};parity_comparisons=[]
    for seed in seeds:
        checkpoint=Path(checkpoint_root)/f'seed{seed}'/'checkpoint.pkl'
        digest=sha256(checkpoint);checkpoint_hashes[str(seed)]=digest
        with checkpoint.open('rb') as handle:record=pickle.load(handle)
        assert record['config']['learning_rate']==.0003 and record['config']['game']=='ALE/SpaceInvaders-v5'
        params=jax.device_put(record['learner'].params);params_by_seed[seed]=params
        eval_rngs=(seed,) if only_native else tuple(sorted(set(rngs)|{seed}))
        original=json.loads((checkpoint.parent/'result.json').read_text())
        for policy_rng in eval_rngs:
            case=dict(label=f'trained_seed{seed}__rng{policy_rng}',kind='trained',training_seed=seed,
                policy_rng=policy_rng,mode='native',checkpoint_sha256=digest)
            report=evaluate_case(params,infer,case,out/case['label'],episodes,
                collect_bank=policy_rng==seed)
            reports.append(report)
            if policy_rng==seed:
                native[seed]=report
                old=np.asarray(original['heldout_evaluation']['trained']['returns'][:episodes])
                delta=np.asarray(report['returns'])-old
                parity_comparisons.append(dict(training_seed=seed,
                    cpu_return_mean=report['mean_return'],original_gpu_return_mean=float(old.mean()),
                    differing_episode_scores=int(np.count_nonzero(delta)),
                    mean_score_difference=float(delta.mean()),max_absolute_score_difference=float(np.abs(delta).max()),
                    note='Exact same savedpolicy,emulatorseeds,samplingRNG; CPU floating-point differences may alter a rare sampled action'))
        # Reproduce initial agent parameters without constructing optimizer or
        # lifetime meta-state: matches initial_learner_state's first split.
        _,learner_key,_=jax.random.split(jax.random.PRNGKey(seed),3)
        net_key,_=jax.random.split(learner_key)
        dummy={'observation':jnp.zeros((1,512),jnp.float32)}
        initial,_=agent._network.init(net_key,dummy,jnp.zeros(1,bool))
        case=dict(label=f'initial_seed{seed}__rng{seed}',kind='initial',training_seed=seed,
            policy_rng=seed,mode='native',checkpoint_sha256=digest)
        report=evaluate_case(initial,infer,case,out/case['label'],episodes)
        reports.append(report)
        old=np.asarray(original['heldout_evaluation']['untrained']['returns'][:episodes])
        delta=np.asarray(report['returns'])-old
        parity_comparisons.append(dict(training_seed=seed,policy='initial',
            cpu_return_mean=report['mean_return'],original_gpu_return_mean=float(old.mean()),
            differing_episode_scores=int(np.count_nonzero(delta)),
            mean_score_difference=float(delta.mean()),max_absolute_score_difference=float(np.abs(delta).max())))
    sensitivity=shared_state_probe(params_by_seed,probability_fn,out,episodes,seeds)
    if not skip_interventions:
        for seed in seeds:
            marginal=np.asarray(native[seed]['action_fractions'],np.float64)
            for mode in ('force_fire','action_histogram'):
                case=dict(label=f'trained_seed{seed}__{mode}',kind='trained',training_seed=seed,
                    policy_rng=seed,mode=mode,checkpoint_sha256=checkpoint_hashes[str(seed)])
                reports.append(evaluate_case(params_by_seed[seed],infer,case,out/case['label'],episodes,
                    marginal=marginal))
    for kind in ('random','always_fire'):
        case=dict(label=kind,kind=kind,training_seed=None,policy_rng=0,mode='native')
        reports.append(evaluate_case(None,infer,case,out/case['label'],episodes))
    for seed in seeds:
        assert checkpoint_hashes[str(seed)]==sha256(Path(checkpoint_root)/f'seed{seed}'/'checkpoint.pkl')
    save(out/'summary.json',dict(cases=reports,state_sensitivity=sensitivity,
        original_gpu_parity=parity_comparisons,checkpoint_sha256=checkpoint_hashes,
        all_checkpoint_files_unchanged=True,optimizer_steps_taken=0,
        training_environment_steps_taken=0,new_evaluation_episodes=len(reports)*episodes,
        runtime=dict(python=platform.python_version(),jax=jax.__version__,devices=list(map(str,jax.devices()))),
        environment='Unchanged actualALE SpaceInvaders RAMstack4,frameskip4,sticky.25,rawrewards,noextraresetwrappers',
        interpretation='Descriptivebehavior and frozenactioninterventions; not atrainingfix orparameter update experiment'))
    print('ATARI_FROZEN_COMPLETE',len(reports),'cases',len(reports)*episodes,'evaluationepisodes',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='results/atari_investigation/frozen')
    parser.add_argument('--checkpoint-root',default='results/atari');parser.add_argument('--episodes',type=int,default=64)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);parser.add_argument('--rngs',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--skip-interventions',action='store_true');parser.add_argument('--only-native',action='store_true')
    args=parser.parse_args();run(args.out,args.checkpoint_root,args.episodes,args.seeds,args.rngs,args.skip_interventions,args.only_native)
