"""Continue Disco103 discovery on real two-box rewards at a matched physical-move budget."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import rlax
from disco_rl import types, utils
from disco_rl.value_fns.value_fn import ValueFunction

from diagnostics.common import save
from disco_experiments.agents import load_disco103, weight_sha256
from disco_experiments.intrinsic import Trainable, apply_gradient, chunk_rollout, masked_mean
from disco_experiments.intrinsic_experiment import (
    DISCOVERY_CONFIG, DISCOVERY_OUTPUT, discovery_move_schedule,
    build, distance, finite_metrics, make_lifetime, read_checkpoint,
)
from disco_experiments.intrinsic_scale import OUTPUT, digest
from disco_experiments.release_train import atomic_pickle, collect_fn


def value_transitions(rollout):
    # ValueFunction reads rewards[:-1] at action indices. Our actor records rewards on arrival.
    def after_action(x):
        return jnp.concatenate((x[1:], jnp.zeros_like(x[:1])))
    return rollout.replace(rewards=after_action(rollout.rewards),
                           discounts=after_action(rollout.discounts))


def query_collector(env, agent, slots=64):
    batch = env.batch_size

    def sample(params, key, ts, actor):
        step, _ = agent.actor_step(params, key, ts, actor)
        return types.ActorRollout(observations=step.observations, rewards=step.rewards,
            discounts=step.discounts, actions=step.actions, logits=step.logits,
            agent_outs={"logits":step.logits}, states={})

    def keep(mask, new, old):
        return jax.tree.map(lambda x, y: jnp.where(
            mask.reshape((batch,) + (1,) * (x.ndim - 1)), x, y), new, old)

    def collect(params, key, actor, es, ts, quota):
        first = sample(params, key, ts, actor)
        buf = jax.tree.map(lambda x: jnp.zeros((slots+1, *x.shape), x.dtype), first)
        start = es.steps
        def body(carry):
            t, key, es, ts, lengths, buf = carry
            key, action_key = jax.random.split(key)
            record = sample(params, action_key, ts, actor)
            active = es.steps - start < quota
            new_es, new_ts = env.step(es, record.actions)
            buf = jax.tree.map(lambda a, x: a.at[t].set(x), buf, record)
            return (t+1, key, keep(active,new_es,es), keep(active,new_ts,ts), lengths+active, buf)
        def more(carry):
            t, _, es, _, _, _ = carry
            return (t < slots) & jnp.any(es.steps - start < quota)
        _, key, es, ts, lengths, buf = jax.lax.while_loop(
            more, body, (0, key, es, ts, jnp.zeros(batch,jnp.int32), buf))
        lanes = jnp.arange(batch)
        bootstrap = sample(params, key, ts, actor)
        buf = jax.tree.map(lambda a,x:a.at[lengths,lanes].set(x), buf, bootstrap)
        # Left-aligning padding before real data keeps every true bootstrap at index -1.
        indices = jnp.arange(slots+1)[:,None] - (slots-lengths)
        rollout = jax.tree.map(lambda a: a[jnp.maximum(indices,0),lanes], buf)
        active = (indices[:-1]>=0) & rollout.discounts[:-1]
        return es, ts, rollout, active, lengths
    return jax.jit(collect)


def normalized_advantage(critic, state, advantages, mask):
    # Same EMA and debiasing as the release, computed only on legitimate query actions.
    decay = critic.config.ema_decay
    old = state.adv_ema_state
    moments = types.EmaState(
        moment1=decay*old.moment1+(1-decay)*masked_mean(advantages, mask),
        moment2=decay*old.moment2+(1-decay)*masked_mean(advantages**2, mask),
        decay_product=decay*old.decay_product)
    return critic._adv_ema.normalize(advantages, moments)


def make_update(agent, critic, optimizer, inner_length):
    """The released notebook's policy gradient, V-trace critic and five regularization terms."""
    def loss(phi, learner, value, support, query, valid, key):
        batches = chunk_rollout(support, inner_length)
        def inner(carry, item):
            learner, value = carry
            batch, rng = item
            old_params = learner.params
            learner, _, logs = agent.learner_step(rng, batch, learner, {}, phi, is_meta_training=True)
            old_out, _ = agent.unroll_net(old_params, {}, batch)
            value, _, _ = critic.update(value, value_transitions(batch), old_out["logits"])
            m = logs["meta_out"]
            dp, dy, dz = m["pi"], m["y"], m["z"]
            targets = [jnp.square(jnp.mean(x, axis=(0,1,2))).mean() for x in (dp,dy,dz)]
            kl = rlax.categorical_kl_divergence(jax.lax.stop_gradient(m["target_out"]["logits"][:-1]),dp)
            return (learner,value), (sum(targets),kl.mean())
        (learner,value),(means,kl) = jax.lax.scan(
            inner, (learner,value), (batches,jax.random.split(key,batches.rewards.shape[0])))
        out, _ = agent.unroll_net(learner.params, {}, query)
        logits, actions = out["logits"][:-1], query.actions[:-1]
        values, _, _, _ = critic.get_value_outs(value, value_transitions(query), out["logits"])
        advantage = jax.lax.stop_gradient(normalized_advantage(critic,value,values.adv,valid))
        pg = masked_mean(utils.differentiable_policy_gradient_loss(logits,actions,advantage,False),valid)
        entropy = lambda x: distrax.Softmax(logits=x).entropy()
        valid_obs = jnp.concatenate((valid,jnp.ones_like(valid[:1])),0)
        regularizer = (-.01*masked_mean(entropy(logits),valid)
                       -.001*masked_mean(entropy(out["y"]),valid_obs)
                       -.001*masked_mean(entropy(utils.batch_lookup(out["z"][:-1],actions)),valid)
                       +.001*means.mean()+.01*kl.mean())
        return pg+regularizer, (learner, value, pg, regularizer)

    @jax.jit
    def update(rule,learner,value,support,query,valid,key):
        (objective,(learner,value,pg,reg)), grad = jax.value_and_grad(loss,has_aux=True)(
            rule.params,learner,value,support,query,valid,key)
        rule = apply_gradient(rule,grad,optimizer)
        metrics = dict(meta_loss=objective,policy_gradient_loss=pg,regularizer=reg,
                       rule_grad=optax.global_norm(grad),
                       forward_grad=optax.global_norm(grad["lstm/~/meta_lstm/~unroll/lstm/linear"]),
                       backward_grad=optax.global_norm(grad["lstm/lstm/linear"]))
        return rule,learner,value,metrics
    return update


def run(out, reference, config_path=DISCOVERY_CONFIG):
    if jax.devices()[0].platform != "gpu":
        raise RuntimeError("Run discovery on a Runpod GPU")
    config = json.loads(config_path.read_text())
    schedule = None
    if reference is not None:
        reference_manifest = json.loads(reference.with_name("manifest.json").read_text())
        if reference_manifest["config"] != config:
            raise ValueError("Reference discovery used different settings")
        schedule = discovery_move_schedule(config, json.loads(reference.read_text()))
    info = dict(config=config, method="disco103_further", reward_source="external",
                disco103_sha256=weight_sha256(), core_sha256=digest(Path(__file__)),
                reference_sha256=digest(reference) if reference else None, jax=jax.__version__, device=jax.devices()[0].device_kind,
                meta_objective="Released Disco103 policy gradient, V-trace critic, entropy, target means and KL",
                time_alignment="Arrival rewards and terminal discounts are aligned to their acting transition for V-trace",
                query_behavior=("Pre-update behaviour as in the released notebook; exact matched physical moves per window" if schedule is not None
                                else "Pre-update behaviour; fixed query trajectory length"))
    manifest=out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())!=info:
        raise ValueError("Discovery output protocol mismatch")
    save(manifest,info)
    checkpoint=out/"discovery.pkl"
    if (out/"discovery.json").exists() and checkpoint.exists():
        return
    env,agent=build(config,config["meta_streams"],hybrid=False)
    n=env.batch_size
    inner=config["inner_length"]
    start=make_lifetime(env,agent,config["hidden_size"])
    support_fn=collect_fn(env,agent,inner*config["inner_steps"])
    # Bounds include support and query resets. Random two-box boards start with
    # both boxes off target and require at least four pushes.
    support_slots = inner * config["inner_steps"]
    minimum_moves = 5 if config.get("task", "fixed_two") == "fixed_two" else 4
    max_query_moves = config["query_length"] + (support_slots + minimum_moves) // (minimum_moves + 1)
    query_fn = query_collector(
        env, agent, max_query_moves + (max_query_moves + minimum_moves - 1) // minimum_moves + 1)
    fixed_query = collect_fn(env, agent, config["query_length"]) if schedule is None else None
    vc=types.ValueFnConfig(net="mlp",net_args=dict(dense=(256,256),head_w_init_std=1e-2,action_spec=()),
        learning_rate=config["critic_learning_rate"],max_abs_update=1.,discount_factor=config["outer_discount"],
        td_lambda=.96,outer_value_cost=1.)
    critic=ValueFunction(vc,axis_name=None)
    value_init=jax.jit(critic.initial_state)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(config["rule_learning_rate"]))
    update=make_update(agent,critic,opt,inner)
    initial=load_disco103()
    rule=Trainable(initial,opt.init(initial))
    root_key=jax.random.PRNGKey(config["meta_seed"])
    rows=[]
    completed=0
    elapsed=0.
    if checkpoint.exists():
        saved=read_checkpoint(checkpoint)
        rule,rows,completed,elapsed=jax.device_put(saved["rule"]),saved["history"],saved["lifetimes"],saved["seconds"]
    began=time.monotonic()
    for life in range(completed,config["lifetimes"]):
        life_key=jax.random.fold_in(root_key,life+1)
        key,state=start(life_key)
        actor,es,ts,learner=state.actor,state.env_state,state.timestep,state.learner
        value=value_init(jax.random.fold_in(life_key,710),ts.observation)
        for w in range(config["windows_per_lifetime"]):
            key,sample=jax.random.split(key)
            sk,lk,qk=jax.random.split(sample,3)
            before=es.steps
            actor,es,ts,support,_,_=support_fn(learner.params,actor,es,ts,sk)
            support_moves=jnp.sum(es.steps-before)
            if fixed_query is not None:
                actor, es, ts, query, _, _ = fixed_query(learner.params, actor, es, ts, qk)
                valid = query.discounts[:-1] > 0
                lengths = jnp.full((n,), config["query_length"], dtype=jnp.int32)
                query_moves = valid.sum()
            else:
                query_moves = schedule[len(rows)] - support_moves
                extra = (jnp.arange(n) - w) % n < query_moves % n
                quota = query_moves // n + extra.astype(jnp.int32)
                es, ts, query, valid, lengths = query_fn(learner.params, qk, actor, es, ts, quota)
            count = int(np.asarray(es.steps - before).sum())
            if count != int(support_moves + query_moves) or int(valid.sum()) != int(query_moves):
                raise RuntimeError(f"Discovery action budget mismatch at {life}/{w}: {count}")
            rule,learner,value,logs=update(rule,learner,value,support,query,valid,lk)
            metrics=finite_metrics(logs)
            rows.append(dict(lifetime=life,window=w,steps=count,support_moves=int(support_moves),
                             query_moves=int(query_moves),query_slots_per_stream=np.asarray(lengths).tolist(),
                             query_external=float((query.rewards[1:]*valid).sum()),
                             support_external=float(support.rewards[1:].sum()),**metrics))
        seconds=elapsed+time.monotonic()-began
        atomic_pickle(checkpoint,dict(rule=jax.device_get(rule),lifetimes=life+1,history=rows,seconds=seconds))
        print(f"Discovery {life+1}/{config['lifetimes']}, {sum(r['steps'] for r in rows):,} moves",flush=True)
    change=float(distance(rule.params,initial))
    if not np.isfinite(change) or change<=0 or any(max(r[k] for r in rows)<=0 for k in ("forward_grad","backward_grad")):
        raise RuntimeError("Both recurrent paths of the released rule must receive gradients")
    save(out/"discovery.json",dict(physical_steps=sum(r["steps"] for r in rows),
         lifetimes=config["lifetimes"],meta_updates=len(rows),inner_updates=len(rows)*config["inner_steps"],
         rule_change_l2=change,rule_architecture="released_disco103",reward_source="external",
         query_external=sum(r["query_external"] for r in rows),seconds=elapsed+time.monotonic()-began,history=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT/"discovery")
    query_budget = parser.add_mutually_exclusive_group()
    query_budget.add_argument("--reference", type=Path, default=DISCOVERY_OUTPUT/"discovery.json")
    query_budget.add_argument("--fixed-query-length", action="store_true",
                              help="Use the configured query length when running standalone discovery.")
    parser.add_argument("--config", type=Path, default=DISCOVERY_CONFIG)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/".lock").open("a") as guard:
        # A comparison can attach while its matched discovery is already in progress.
        fcntl.flock(guard, fcntl.LOCK_EX)
        run(args.output, None if args.fixed_query_length else args.reference, args.config)
