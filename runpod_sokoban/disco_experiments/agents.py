"""Shared Disco103 weights loader and legacy intrinsic-reward experiment agent."""
import hashlib
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import agent as official_agent, types
from disco_rl.networks.nets import MLPHeadNet
from disco_experiments import ROOT

WEIGHTS = ROOT / "vendor/disco_rl/disco_rl/update_rules/weights/disco_103.npz"


def load_disco103():
    with np.load(WEIGHTS, allow_pickle=False) as weights:
        result = {}
        for name in weights.files:
            module, leaf = name.rsplit("/", 1)
            result.setdefault(module, {})[leaf] = jnp.asarray(weights[name])
    return result


def weight_sha256():
    return hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()


class VisualPolicy(MLPHeadNet):
    def _embedding_pass(self, inputs, should_reset=None):
        del should_reset
        x = inputs["observation"]
        # Table 1: Conv(16, 3, stride 1), FC(64), ReLU. Padding unspecified;
        # VALID is an explicit reconstruction choice.
        x = jax.nn.relu(hk.Conv2D(16, 3, stride=1, padding="VALID", name="visual_conv")(x))
        x = hk.Flatten()(x)
        return jax.nn.relu(hk.Linear(64, name="visual_fc")(x))


def create_agent(env, rule="disco", learning_rate=3e-4, model_size=32):
    settings = (official_agent.get_settings_disco() if rule == "disco"
                else official_agent.get_settings_actor_critic())
    settings.learning_rate = learning_rate
    if rule == "actor_critic":
        settings.hyper_params.entropy_cost = .01
        # Keep all other official rule/optimizer settings. This is a release
        # actor-critic control, not a claimed reproduction of Extrinsic-EP.
    settings.net_settings.net_args = dict(
        dense=(64,), model_arch_name="lstm", head_w_init_std=1e-2,
        model_kwargs=dict(head_mlp_hiddens=(model_size,), lstm_size=model_size))
    agent = official_agent.Agent(
        single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=settings,
        batch_axis_name=None)
    # Upstream's factory only exposes an MLP. Replace only the policy torso;
    # use its original output heads, action model, losses and optimizer.
    def net():
        return VisualPolicy(
            out_spec=agent.update_rule.flat_output_spec(env.single_action_spec()),
            action_spec=env.single_action_spec(), head_w_init_std=1e-2,
            model_out_spec=agent.update_rule.model_output_spec(env.single_action_spec()),
            model_arch_name="lstm", model_kwargs=dict(
                head_mlp_hiddens=(model_size,), lstm_size=model_size),
            module_name="visual_policy")
    transformed = hk.without_apply_rng(hk.transform_with_state(lambda x, reset: net()(x, reset)))
    unroll = hk.without_apply_rng(hk.transform_with_state(lambda x, reset: net().unroll(x, reset)))
    agent._network = types.PolicyNetwork(init=transformed.init,
                                        one_step=transformed.apply, unroll=unroll.apply)
    return agent
