"""Controlled Sokoban variants. Historical adapter is left byte-for-byte intact."""
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from disco_experiments import sokoban_env

# The top-level checkout also contains the earlier four-box-only adapter.
if hasattr(sokoban_env, "BoxCountSokoban"):
    StackedSokoban = sokoban_env.StackedSokoban
    BoxCountSokoban = sokoban_env.BoxCountSokoban
else:
    from runpod_sokoban.disco_experiments.sokoban_env import StackedSokoban, BoxCountSokoban

class CompletionReward:
    def __init__(self, n): self.n=n
    def count_targets(self,s):
        return ((s.fixed_grid==2)&(s.variable_grid==4)).sum()
    def __call__(self,state,action,next_state):
        return jnp.asarray(10.*(self.count_targets(next_state)==self.n),jnp.float32)

class DiagnosticEnv(StackedSokoban):
    def __init__(self,boards,batch_size,*,num_boxes=2,eval_mode=False,reward_mode='sparse',reset_mode='explicit',time_limit=120):
        super().__init__(boards,batch_size,eval_mode,4,num_boxes,terminal_observation_reset=True)
        self.reset_mode=reset_mode
        self.core=BoxCountSokoban(num_boxes=num_boxes,generator=self.levels,time_limit=time_limit)
        if reward_mode=='sparse': self.core.reward_fn=CompletionReward(num_boxes)
        elif reward_mode!='dense': raise ValueError(reward_mode)
    def _step(self,s,action):
        if self.reset_mode=='official' and not self.eval_mode:
            def reset(old):
                new,_=self._initial(old.rng)
                return new._replace(steps=old.steps,episodes=old.episodes,solves=old.solves,
                    return_sum=old.return_sum,max_boxes_sum=old.max_boxes_sum)
            s=jax.lax.cond(s.last,reset,lambda x:x,s)
        return super()._step(s,action)

def fixed_board(n):
    fixed=np.ones((1,10,10),np.uint8); fixed[:,2:7,2:7]=0
    variable=np.zeros_like(fixed)
    fixed[0,3,5]=2;variable[0,3,4]=4;variable[0,3,3]=3
    if n==2: fixed[0,5,5]=2;variable[0,5,4]=4
    return fixed,variable

def dataset_for(task):
    root = Path(__file__).resolve().parents[1]
    if task == 'randomized_one':
        return root / 'data/one_box/levels.npz'
    if task != 'randomized_two':
        raise ValueError(f'Unknown randomized Sokoban task: {task}')
    dataset = root / 'data/two_box/levels.npz'
    if not dataset.is_file():
        dataset = root / 'runpod_sokoban/data/two_box/levels.npz'
    return dataset


def boards_for(task):
    if task=='fixed_one': b=fixed_board(1);return b,b,1
    if task=='fixed_two': b=fixed_board(2);return b,b,2
    dataset = dataset_for(task)
    boxes = 1 if task == 'randomized_one' else 2
    with np.load(dataset,allow_pickle=False) as a:
        return (a['train_fixed'],a['train_variable']),(a['valid_fixed'],a['valid_variable']),boxes
