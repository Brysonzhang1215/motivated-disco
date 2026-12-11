import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from diagnostics.env import DiagnosticEnv

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)

def entropy(logits):
    p=jax.nn.softmax(logits);return -(p*jax.nn.log_softmax(logits)).sum(-1)

def kl(a,b):
    return (jax.nn.softmax(a)*(jax.nn.log_softmax(a)-jax.nn.log_softmax(b))).sum(-1)

def finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))

def evaluator(boards,n,policy,*,reward_mode='sparse',reset_mode='explicit',repeats=1):
    boards=tuple(np.repeat(x,repeats,axis=0) for x in boards)
    env=DiagnosticEnv(boards,len(boards[0]),num_boxes=n,eval_mode=True,reward_mode=reward_mode,reset_mode=reset_mode)
    def evaluate(params,key,greedy=False):
        key,ekey=jax.random.split(key);s,ts=env.reset_ids(ekey,jnp.arange(env.batch_size))
        def step(carry,key):
            s,ts=carry;logits=policy(params,ts.observation)
            a=jnp.where(greedy,jnp.argmax(logits,-1),jax.random.categorical(key,logits)).astype(jnp.int32)
            active=~s.last;new,nt=env.step(s,a)
            blocked=jnp.all(new.board.variable_grid==s.board.variable_grid,axis=(1,2))&active
            return (new,nt),(entropy(logits)*active,active,blocked)
        (s,_),(ent,active,blocked)=jax.lax.scan(step,(s,ts),jax.random.split(key,120))
        return dict(success_rate=s.solves.mean(),external_return=s.return_sum.mean(),boxes=s.episode_max_boxes.mean(),
            final_boxes=jax.vmap(env.boxes)(s.board).mean(),deadlock_rate=jax.vmap(env.corner_deadlock)(s.board).mean(),
            entropy=ent.sum()/active.sum(),blocked_fraction=blocked.sum()/active.sum(),episodes=env.batch_size)
    return jax.jit(evaluate)

def host(x): return {k:float(v) for k,v in jax.device_get(x).items()}
