"""Run the paired native Crafter experiment on a Runpod GPU."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from dm_env import specs
from disco_rl import agent as official

from disco_experiments import ROOT
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.crafter_discovery import ExternalDiscovery, discovery_functions
from disco_experiments.crafter_native import actor_fn, collect, normalized, pack, score
from disco_experiments.crafter_world import ActorWorld
from disco_experiments.intrinsic import ContextDiscoRule, IntrinsicDisco, zero_memory
from disco_experiments.spatial_policy import spatial_network


def atomic(path, data, binary=False):
    temporary = path.with_suffix(path.suffix+'.part')
    with temporary.open('wb' if binary else 'w') as f:
        if binary:
            pickle.dump(data, f, protocol=5)
        else:
            json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def restore(path):
    with path.open('rb') as f:
        return pickle.load(f)


def digest(params):
    h = sha256()
    for leaf in jax.tree.leaves(params):
        t = np.asarray(leaf)
        h.update(str((t.dtype, t.shape)).encode())
        h.update(t.tobytes())
    return h.hexdigest()


def build(c, hybrid):
    obs = specs.Array((64,64,12), np.float32)
    actions = specs.BoundedArray((), np.int32, minimum=0, maximum=16)
    settings = official.get_settings_disco()
    settings.learning_rate = c['agent_learning_rate']
    a = official.Agent(agent_settings=settings, batch_axis_name=None,
                       single_observation_spec={'observation':obs}, single_action_spec=actions)
    if hybrid:
        a.update_rule = ContextDiscoRule(settings.update_rule, obs, 17)
    a._network = spatial_network(a, channels=(16,24,24,16), hidden_size=192, cell_pixels=1)
    return a


def model_for(a, c):
    return IntrinsicDisco(a, c['hidden_size'], c['rule_learning_rate'],
                          c['reward_learning_rate'], c['critic_learning_rate'],
                          c['lifetime_discount'], c['outer_discount'])


def world_group(stack, count):
    worlds = [ActorWorld() for _ in range(count)]
    for w in worlds:
        stack.callback(w.close)
    return worlds


def scalar_metrics(values):
    out = {k:float(v) for k,v in jax.device_get(values).items()}
    if not np.isfinite(list(out.values())).all():
        raise FloatingPointError(out)
    return out


def discover(c, out, worlds, smoke, through=None, external=False):
    a = build(c, not external)
    m = ExternalDiscovery(a,c) if external else model_for(a,c)
    predict = actor_fn(a)
    adapt, query_grads, apply = m.functions() if external else discovery_functions(m,c['inner_length'])
    n = len(worlds)
    root = jax.random.PRNGKey(c['discovery_seed'] + (999 if smoke else 0))
    released = load_disco103()
    from disco_rl import types
    example = types.ActorRollout(observations={'observation':jnp.zeros((2,n,64,64,12))},
            actions=jnp.zeros((2,n), jnp.int32), rewards=jnp.zeros((2,n)),
            discounts=jnp.ones((2,n),bool), states={}, logits=jnp.zeros((2,n,17)), agent_outs={})
    models = jax.jit(m.initialize)(root, example, released)
    checkpoint = out/'discovery.pkl'
    history = []
    start_at = 0
    if checkpoint.exists():
        d = restore(checkpoint)
        models, history, start_at = jax.device_put(d['models']), d['history'], d['lifetimes']
    initial = jax.jit(a.initial_learner_state)
    windows = 2 if smoke else c['windows_per_lifetime']
    limit = 1 if smoke else c['lifetimes']
    for life in range(start_at, min(limit,through) if through is not None else limit):
        key = jax.random.fold_in(root,life+1)
        rng = np.random.default_rng(np.random.SeedSequence([c['discovery_seed'],life, int(smoke)]))
        for i,w in enumerate(worlds):
            w.initialize((900000 if smoke else 100000)+life*n+i)
        learner = initial(key)
        rm = vm = zero_memory(n,c['hidden_size'])
        for window in range(windows):
            begin = time.monotonic()
            before = np.array([w.moves for w in worlds])
            support = pack(collect(worlds, predict, learner.params, rng,
                                   slots=c['inner_steps']*c['inner_length']))
            support_n = np.array([w.moves for w in worlds])-before
            key, ak = jax.random.split(key)
            # JAX retains the differentiable adaptation while the actual host worlds advance.
            if external:
                theta,pull,next_learner=jax.vjp(lambda rule:adapt(rule,learner,support,ak),
                                                models.rule.params,has_aux=True)
            else:
                def adapt_params(rule, reward):
                    return adapt(rule, reward, learner, rm, support, ak)
                theta, pull, (next_learner, after_support, sr) = jax.vjp(
                    adapt_params, models.rule.params, models.reward.params, has_aux=True)
            jax.block_until_ready(theta)
            t1 = time.monotonic()
            query = pack(collect(worlds, predict, theta, rng,
                                 physical=c['actions_per_window']//n-support_n), multiple=32)
            t2 = time.monotonic()
            if external:
                pg,gc,stats=query_grads(models,theta,support,query,window+1==windows)
                gr,=pull(pg)
                models,norms=apply(models,gr,gc)
            else:
                ai, al, gc, gl, rm, vm, stats = query_grads(models,theta,support,query,sr,after_support,
                                                            vm,window+1==windows)
                gr, _ = pull(ai)
                _, gg = pull(al)
                models, norms = apply(models, gr, gg, gc, gl)
            learner = next_learner
            row = scalar_metrics({**stats,**norms})
            assert row['physical_moves']==c['actions_per_window']
            np.testing.assert_array_equal(np.array([w.moves for w in worlds])-before,
                                          np.full(n,c['actions_per_window']//n))
            row.update(lifetime=life, window=window, seconds=time.monotonic()-begin,
                       support_and_adapt_s=t1-begin, query_collect_s=t2-t1)
            history.append(row)
            print(json.dumps(row), flush=True)
            atomic(out/'discovery-progress.json', dict(lifetimes=life, row=row,
                   physical_moves=(life*windows+window+1)*c['actions_per_window']))
        atomic(checkpoint,dict(lifetimes=life+1,models=jax.device_get(models),history=history),True)
    if through is not None and through < limit:
        return
    norms=['forward_grad','backward_grad','rule_grad','outer_grad']
    if not external:
        norms+=['reward_grad','lifetime_grad']
    if not all(max(r[k] for r in history)>0 for k in norms):
        raise RuntimeError('A discovery component never received a gradient')
    atomic(out/'discovery.json',dict(lifetimes=limit,windows=limit*windows,
           physical_moves=int(sum(r['physical_moves'] for r in history)),
           inner_updates=limit*windows*c['inner_steps'],
           rule_digest=digest(models.rule.params), released_rule_digest=digest(released),
           rule_architecture='disco103' if external else 'context_disco103',
           reward_source='native' if external else 'learned',
           reward_digest=None if external else digest(models.reward.params)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['further-transfer-preflight','external-discovery','external-preflight','calibrate','preflight','transfer-preflight','discovery','baseline','hybrid','compare'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--through-lifetime',type=int)
    args=p.parse_args()
    c=json.loads((ROOT/'configs/crafter_pilot.json').read_text())
    if jax.devices()[0].platform!='gpu' or version('crafter')!=c['crafter_version']:
        raise RuntimeError('Use the native Crafter 1.8.3 Runpod GPU runtime')
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(config=c, released_sha256=weight_sha256(), jax=jax.__version__,
                  device=jax.devices()[0].device_kind, crafter=version('crafter'))
    manifest=args.output/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=protocol:
        raise ValueError('Run directory has a different protocol')
    atomic(manifest,protocol)
    with ExitStack() as stack:
        if args.stage in ('discovery','preflight','external-discovery','external-preflight'):
            worlds=world_group(stack,c['discovery_streams'])
            discover(c,args.output,worlds,args.stage.endswith('preflight'),args.through_lifetime,
                     external=args.stage.startswith('external-'))
        else:
            from disco_experiments.crafter_transfer import transfer,compare
            if args.stage=='further-transfer-preflight':
                c=dict(c,training_seed=250,fresh_actions=2352,heldout_worlds=2,lifetimes=1,
                       milestones=[0,1792,1848,2352],evaluation_base=5_000_000)
                worlds=world_group(stack,c['actor_streams'])
                transfer(c,args.output,worlds,'further')
            elif args.stage=='calibrate':
                c=dict(c,training_seed=250,fresh_actions=13440,heldout_worlds=2,lifetimes=1,
                       milestones=[0,1792,1848,2352,13440],evaluation_base=5_000_000,calibrate=True)
                worlds=world_group(stack,c['actor_streams'])
                for hybrid in (False,True):
                    transfer(c,args.output,worlds,hybrid)
            elif args.stage=='transfer-preflight':
                c=dict(c,training_seed=250,fresh_actions=2352,heldout_worlds=2,lifetimes=1,
                       milestones=[0,1792,1848,2352], evaluation_base=5_000_000)
                worlds=world_group(stack,c['actor_streams'])
                for arm in (False,True):
                    transfer(c,args.output,worlds,arm)
                compare(c,args.output)
            elif args.stage=='compare':
                worlds=world_group(stack,c['actor_streams'])
                compare(c,args.output,worlds)
            else:
                worlds=world_group(stack,c['actor_streams'])
                dev=world_group(stack,c['actor_streams'])
                transfer(c,args.output,worlds,args.stage=='hybrid',development=dev)


if __name__=='__main__':
    main()
