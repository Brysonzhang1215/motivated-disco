import jax.numpy as jnp
import numpy as np
from diagnostics.ppo import gae

def test_gae_does_not_bootstrap_across_terminal_or_dummy_reset():
    # Two separate one-action solves with an ignored reset transition between them.
    r=jnp.array([[10.],[0.],[10.]])
    v=jnp.array([[2.],[7.],[3.]])
    nv=jnp.array([[99.],[3.],[99.]])
    done=jnp.array([[1.],[0.],[1.]])
    valid=jnp.array([[1.],[0.],[1.]])
    a,target=gae(r,v,nv,done,valid)
    np.testing.assert_allclose(a,[[8.],[0.],[7.]])
    np.testing.assert_allclose(target,[[10.],[7.],[10.]])
