"""Two meta-gradients through the same K Disco updates with native host rollouts."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from disco_experiments.crafter_native import normalized
from disco_experiments.intrinsic import (MetaModels, apply_gradient, bootstrapped_returns,
                                         chunk_rollout, learning_rollout, masked_mean, policy_loss)


def inner_updates(agent, rule, learner, raw, key, inner_length):
    batches = chunk_rollout(raw, inner_length)
    keys = jax.random.split(key, len(batches.actions))

    @jax.checkpoint
    def update(state, item):
        batch, rng = item
        state, _, _ = agent.learner_step(rng, normalized(batch), state, {}, rule,
                                         is_meta_training=True)
        return state, None

    learner, _ = jax.lax.scan(update, learner, (batches, keys))
    return learner


def discovery_functions(model, inner_length):
    agent = model.agent

    @jax.jit
    def adapt(rule, generator, learner, memory, raw, key):
        obs = normalized(raw)
        intrinsic, memory = model.reward.apply(generator, obs, memory)
        learner = inner_updates(agent, rule, learner, learning_rollout(raw, intrinsic), key, inner_length)
        return learner.params, (learner, memory, intrinsic)

    @jax.jit
    def query_grads(models, theta, support, query, support_rewards, reward_memory,
                    value_memory, lifetime_ends):
        s, q = normalized(support), normalized(query)
        q_rewards, next_reward = model.reward.apply(models.reward.params, q, reward_memory)
        s_active, q_active = s.discounts[:-1], q.discounts[:-1]
        active = jnp.concatenate([s_active, q_active])
        qlen = len(q_active)

        def objective(sv, qv, sr, qr, sc, qc, gamma):
            # Keep each segment's own last observation, including the real support
            # boundary. Query lanes are left padded and all end at true bootstraps.
            bootstrap = jnp.where(lifetime_ends, 0., qv[-1])
            returns = bootstrapped_returns(jnp.concatenate([sr, qr]), active,
                                           jnp.concatenate([sc, qc]), bootstrap, gamma)
            a = jax.lax.stop_gradient(returns) - jnp.concatenate([sv[:-1], qv[:-1]])
            return .5 * masked_mean(a**2, active), a[-qlen:]

        def critic_loss(params):
            sv = model.critic.apply(params, s.observations)
            qv = model.critic.apply(params, q.observations)
            return objective(sv, qv, support_rewards, q_rewards, s.discounts[1:],
                             q.discounts[1:], model.gamma_outer)

        def lifetime_loss(params):
            sv, memory = model.lifetime.apply(params, s, value_memory)
            qv, memory = model.lifetime.apply(params, q, memory)
            loss, advantage = objective(sv, qv, s.rewards[1:], q.rewards[1:],
                                        jnp.ones_like(s_active), jnp.ones_like(q_active),
                                        model.gamma_life)
            return loss, (advantage, memory)

        (ci, ai), gc = jax.value_and_grad(critic_loss, has_aux=True)(models.critic.params)
        (cl, (al, next_value)), gl = jax.value_and_grad(lifetime_loss, has_aux=True)(models.lifetime.params)
        clean = learning_rollout(q, q_rewards)
        pg = jax.grad(lambda p, advantage: policy_loss(agent, p, clean, advantage))
        metrics = dict(critic_loss=ci, lifetime_loss=cl, intrinsic_mean=masked_mean(
            jnp.concatenate([support_rewards, q_rewards]), active),
            query_external=masked_mean(q.rewards[1:], q_active),
            query_moves=q_active.sum(), physical_moves=active.sum())
        return pg(theta, ai), pg(theta, al), gc, gl, next_reward, next_value, metrics

    @jax.jit
    def apply(models, gr, gg, gc, gl):
        result = MetaModels(apply_gradient(models.rule, gr, model.rule_opt),
                            apply_gradient(models.reward, gg, model.reward_opt),
                            apply_gradient(models.lifetime, gl, model.value_opt),
                            apply_gradient(models.critic, gc, model.value_opt))
        norms = dict(rule_grad=optax.global_norm(gr), reward_grad=optax.global_norm(gg),
                     outer_grad=optax.global_norm(gc), lifetime_grad=optax.global_norm(gl),
                     forward_grad=optax.global_norm(gr['lstm/~/meta_lstm/~unroll/lstm/linear']),
                     backward_grad=optax.global_norm(gr['lstm/lstm/linear']))
        return result, norms

    return adapt, query_grads, apply


class ExternalModels(NamedTuple):
    rule: object
    critic: object


class ExternalDiscovery:
    """Continue the released rule with an external episodic policy-gradient objective."""
    def __init__(self, agent, c):
        from disco_experiments.intrinsic import outer_value_network
        self.agent = agent
        self.critic = outer_value_network(c['hidden_size'])
        self.rule_opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(c['rule_learning_rate']))
        self.value_opt = optax.adam(c['critic_learning_rate'])
        self.gamma = c['outer_discount']
        self.inner_length = c['inner_length']

    def initialize(self, root, example, released):
        from disco_experiments.intrinsic import Trainable
        # Match the hybrid's outer critic draw, shape and optimizer exactly.
        critic_key = jax.random.split(root,4)[3]
        value = self.critic.init(critic_key, example.observations)
        return ExternalModels(Trainable(released,self.rule_opt.init(released)),
                              Trainable(value,self.value_opt.init(value)))

    def functions(self):
        @jax.jit
        def adapt(rule, learner, support, key):
            learner = inner_updates(self.agent,rule,learner,support,key,self.inner_length)
            return learner.params, learner

        @jax.jit
        def gradients(models, theta, support, query, lifetime_ends):
            s,q=normalized(support),normalized(query)
            sa,qa=s.discounts[:-1],q.discounts[:-1]
            active=jnp.concatenate((sa,qa))
            def value_loss(params):
                sv=self.critic.apply(params,s.observations)
                qv=self.critic.apply(params,q.observations)
                targets=bootstrapped_returns(jnp.concatenate((s.rewards[1:],q.rewards[1:])),
                    active,jnp.concatenate((s.discounts[1:],q.discounts[1:])),
                    jnp.where(lifetime_ends,0.,qv[-1]),self.gamma)
                adv=jax.lax.stop_gradient(targets)-jnp.concatenate((sv[:-1],qv[:-1]))
                return .5*masked_mean(adv**2,active),adv[-len(qa):]
            (loss,adv),gc=jax.value_and_grad(value_loss,has_aux=True)(models.critic.params)
            pg=jax.grad(lambda p:policy_loss(self.agent,p,q,adv))(theta)
            return pg,gc,dict(critic_loss=loss,physical_moves=active.sum(),
                              query_moves=qa.sum(),query_external=masked_mean(q.rewards[1:],qa))

        @jax.jit
        def update(models,gr,gc):
            result=ExternalModels(apply_gradient(models.rule,gr,self.rule_opt),
                                  apply_gradient(models.critic,gc,self.value_opt))
            return result,dict(rule_grad=optax.global_norm(gr),outer_grad=optax.global_norm(gc),
                    forward_grad=optax.global_norm(gr['lstm/~/meta_lstm/~unroll/lstm/linear']),
                    backward_grad=optax.global_norm(gr['lstm/lstm/linear']))

        return adapt,gradients,update
