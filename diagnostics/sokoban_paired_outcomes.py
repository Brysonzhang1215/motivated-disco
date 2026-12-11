"""Measure per-episode changes from initial to 50k and 100k on identical draws."""
from pathlib import Path
import pickle
import jax
import jax.numpy as jnp
import numpy as np
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import save
from diagnostics.env import fixed_board, DiagnosticEnv


def run():
    boards = tuple(np.repeat(x,128,axis=0) for x in fixed_board(2))
    env = DiagnosticEnv(boards,128,num_boxes=2,eval_mode=True)
    agent = build_agent(env,{'learning_rate':.0003})
    @jax.jit
    def evaluate(params,key):
        key,reset = jax.random.split(key)
        state,ts = env.reset_ids(reset,jnp.arange(128))
        def step(carry,key):
            state,ts = carry
            logits = agent._network.one_step(params,{},ts.observation,jnp.zeros(128,bool))[0]['logits']
            action = jax.random.categorical(key,logits).astype(jnp.int32)
            return env.step(state,action),None
        (state,_),_ = jax.lax.scan(step,(state,ts),jax.random.split(key,120))
        return state.solves>0
    root = Path('results/sokoban_research')
    reports = []
    for seed in range(3):
        sub = f'fixed_two__fresh0__seed{seed}'
        initial = jax.jit(agent.initial_learner_state)(jax.random.split(jax.random.PRNGKey(seed),4)[1])
        variants = {'initial':initial.params}
        for label,folder in [('raw50k',Path('results/recovery/sokoban_native50k_source')),
                             ('raw100k',root/'native/steps100000')]:
            with (folder/sub/'policy.pkl').open('rb') as handle:
                variants[label] = pickle.load(handle).params
        keys = [jax.random.fold_in(jax.random.PRNGKey(381760+i),seed) for i in range(4)]
        wins = {name:np.concatenate([np.asarray(evaluate(p,k)) for k in keys]) for name,p in variants.items()}
        from scipy.stats import binomtest
        for name in ('initial','raw50k'):
            a,b = wins[name],wins['raw100k']
            gains = int((b&~a).sum())
            losses = int((a&~b).sum())
            p = binomtest(gains,gains+losses,.5).pvalue if gains+losses else 1.
            reports.append(dict(seed=seed,old=name,new='raw100k',episodes=len(b),before=int(a.sum()),after=int(b.sum()),
                                gained=gains,lost=losses,exact_paired_p=float(p)))
    save(root/'paired_native.json', reports)
    print(reports,flush=True)


if __name__ == '__main__':
    run()
