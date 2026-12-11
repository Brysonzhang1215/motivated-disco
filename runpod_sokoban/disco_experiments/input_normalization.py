"""Fixed training-only affine input conditioning; no learned extra parameters."""
import hashlib
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from disco_rl import types


def training_statistics(boards, frame_stack):
    fixed,variable=boards
    frames=np.stack([fixed==1,fixed==2,variable==4,variable==3],axis=-1).astype(np.float32)
    mean=frames.mean(axis=0)
    scale=np.sqrt(np.mean((frames-mean)**2,axis=(0,1,2)))
    scale=np.where(scale>1e-6,scale,1.).astype(np.float32)
    return np.concatenate([mean]*frame_stack,axis=-1),np.tile(scale,frame_stack)


def load_statistics(path, expected_sha256, observation_shape):
    path=Path(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected_sha256,'Input statistics changed'
    with np.load(path,allow_pickle=False) as archive:
        mean=archive['mean'];scale=archive['scale']
    assert mean.dtype==scale.dtype==np.float32
    assert mean.shape==observation_shape and scale.shape==(observation_shape[-1],)
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and (scale>0).all()
    return mean,scale


def condition_network(network,mean,scale):
    """Keep native network/heads, condition their inputs in every call.

    Replay and environment observations remain binary and losslessly packed.
    Current policy, targets and initialization all use the same fixed transform.
    """
    # Binary observations have exactly two values per feature. Precompute their
    # float32 transforms so XLA reciprocal fusion cannot change rounding versus
    # explicitly normalized replay. No observation gradient is used by Disco.
    mean=np.asarray(mean,np.float32);scale=np.asarray(scale,np.float32)
    low=jnp.asarray((np.zeros_like(mean)-mean)/scale)
    high=jnp.asarray((np.ones_like(mean)-mean)/scale)
    def inputs(observation):
        return observation|{'observation':jnp.where(observation['observation']>.5,high,low)}
    return types.PolicyNetwork(
        init=lambda rng,x,reset:network.init(rng,inputs(x),reset),
        one_step=lambda params,state,x,reset:network.one_step(params,state,inputs(x),reset),
        unroll=lambda params,state,x,reset:network.unroll(params,state,inputs(x),reset))
