"""Scaled IMPALA-family encoder with the original Disco prediction heads.

The residual-stage pattern follows DeepMind's IMPALA reference:
https://github.com/google-deepmind/scalable_agent/blob/master/experiment.py
DiscoRL's Methods give widths256/384/384/256 for Atari evaluation, not a
Sokoban-specific backbone. We use that pattern with smaller widths. This is an explicit encoder adaptation,
not a claim to reproduce the unpublished Sokoban-specific visual backbone.
No temporal policy state is introduced; full rule meta-memory is unchanged.
"""
import haiku as hk
import jax
import jax.numpy as jnp
from disco_rl import types
from disco_rl.networks.nets import MLPHeadNet


class SpatialPolicy(MLPHeadNet):
    def __init__(self,*,channels,hidden_size,cell_pixels,**kwargs):
        super().__init__(**kwargs)
        if len(channels)!=4: raise ValueError('Retain all four convolutional groups')
        if cell_pixels<1: raise ValueError('Cell resolution must be positive')
        self.channels=tuple(channels)
        self.hidden_size=hidden_size
        self.cell_pixels=cell_pixels

    def _embedding_pass(self,inputs,should_reset=None):
        del should_reset
        x=inputs['observation']
        # Nearest-neighbour expansion adds no state information or solver hints;
        # it avoids collapsing a 10x10 board too early across four pooling stages.
        x=jnp.repeat(jnp.repeat(x,self.cell_pixels,axis=1),self.cell_pixels,axis=2)
        for group,width in enumerate(self.channels):
            x=hk.Conv2D(width,3,padding='SAME',name=f'group{group}_entry')(x)
            x=hk.max_pool(x,window_shape=(1,3,3,1),strides=(1,2,2,1),padding='SAME')
            for block in range(2):
                residual=x
                x=hk.Conv2D(width,3,padding='SAME',name=f'group{group}_block{block}_a')(jax.nn.relu(x))
                x=hk.Conv2D(width,3,padding='SAME',name=f'group{group}_block{block}_b')(jax.nn.relu(x))
                x=x+residual
        x=hk.Flatten()(jax.nn.relu(x))
        return jax.nn.relu(hk.Linear(self.hidden_size,name='spatial_embedding')(x))


def spatial_network(agent,channels=(16,24,24,16),hidden_size=192,cell_pixels=2):
    """Replace only the encoder; keep the release head/action-model classes."""
    def model():
        return SpatialPolicy(channels=channels,hidden_size=hidden_size,cell_pixels=cell_pixels,
            out_spec=agent.update_rule.flat_output_spec(agent.single_action_spec),
            action_spec=agent.single_action_spec,
            head_w_init_std=agent.settings.net_settings.net_args.head_w_init_std,
            model_out_spec=agent.update_rule.model_output_spec(agent.single_action_spec),
            model_arch_name='lstm',
            model_kwargs=agent.settings.net_settings.net_args.model_kwargs.to_dict(),
            module_name='scaled_impala')
    step=hk.without_apply_rng(hk.transform_with_state(lambda x,reset:model()(x,reset)))
    unroll=hk.without_apply_rng(hk.transform_with_state(lambda x,reset:model().unroll(x,reset)))
    return types.PolicyNetwork(init=step.init,one_step=step.apply,unroll=unroll.apply)
