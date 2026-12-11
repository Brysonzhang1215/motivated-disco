"""Small CNN experiment with the official output heads and action model."""
import haiku as hk
import jax
from disco_rl import types
from disco_rl.networks.nets import MLPHeadNet

class CNN(MLPHeadNet):
    def _embedding_pass(self,inputs,should_reset=None):
        x=inputs['observation']
        for i in range(2): x=jax.nn.relu(hk.Conv2D(16,3,padding='SAME',name=f'conv{i}')(x))
        return jax.nn.relu(hk.Linear(128,name='embedding')(hk.Flatten()(x)))

def cnn_network(agent):
    def net():
        return CNN(out_spec=agent.update_rule.flat_output_spec(agent.single_action_spec),
            action_spec=agent.single_action_spec,head_w_init_std=1e-2,
            model_out_spec=agent.update_rule.model_output_spec(agent.single_action_spec),
            model_arch_name='lstm',model_kwargs=dict(head_mlp_hiddens=(128,),lstm_size=128))
    one=hk.without_apply_rng(hk.transform_with_state(lambda x,r:net()(x,r)))
    unroll=hk.without_apply_rng(hk.transform_with_state(lambda x,r:net().unroll(x,r)))
    return types.PolicyNetwork(init=one.init,one_step=one.apply,unroll=unroll.apply)
