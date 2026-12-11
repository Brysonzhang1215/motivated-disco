"""Export an inference-only actor and confirm its behavior on fresh RNG banks."""
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
from disco_experiments.release_train import atomic_pickle
from disco_experiments.sokoban_train import build_agent
from diagnostics.common import evaluator, host, save
from diagnostics.env import DiagnosticEnv, boards_for
from diagnostics.sokoban_feature_transfer import POLICY_HEAD
from diagnostics.sokoban_credit_update import digest


def run():
    root = Path('results/sokoban_research')
    original = root/'ppo_actor_handoff/policy.pkl'
    updated = root/'actor10k/fixed_two__disco__mlp__0.0003__seed0__sparse__explicit__ppo_actor/policy.pkl'
    with original.open('rb') as handle:
        before = pickle.load(handle).params
    with updated.open('rb') as handle:
        after = pickle.load(handle).params
    restored = dict(after)
    for name in after:
        if '/~_embedding_pass/torso/' in name:
            restored[name] = before[name]
    assert sum('/~_embedding_pass/torso/' in name for name in after) == 2
    assert restored[POLICY_HEAD] is after[POLICY_HEAD]
    destination = root/'fixed_two_actor'
    destination.mkdir(parents=True,exist_ok=True)
    atomic_pickle(destination/'inference_params.pkl',restored)
    models = {'original_ppo_actor':before,'after_disco':after,'restored_encoder':restored}
    metrics = {}
    for task in ('fixed_two','randomized_two'):
        _, boards, boxes = boards_for(task)
        agent = build_agent(DiagnosticEnv(boards,2,num_boxes=boxes),{'learning_rate':.0003})
        def policy(params, obs):
            return agent._network.one_step(params,{},obs,jnp.zeros(obs['observation'].shape[0],bool))[0]['logits']
        score = evaluator(boards,boxes,policy,repeats=128 if task=='fixed_two' else 1)
        metrics[task] = {}
        for name, params in models.items():
            trials = [host(score(params,jax.random.PRNGKey(692158+i))) for i in range(8)]
            metrics[task][name] = dict(episodes=1024,solves=sum(round(128*t['success_rate']) for t in trials),
                                       greedy_rate=host(score(params,jax.random.PRNGKey(692158),True))['success_rate'])
    report = dict(config=dict(task='fixed_two',encoder='mlp',inference_only=True),scores=metrics,
                  donor_path=str(original),donor_sha256=digest(original),trained_path=str(updated),trained_sha256=digest(updated),
                  inference_sha256=digest(destination/'inference_params.pkl'),
                  provenance='PPO-trained input layers restored after 10k Disco steps. Updated Disco actor head and auxiliary parameters. Inference weights only.')
    save(destination/'result.json',report)
    print(metrics,flush=True)


if __name__ == '__main__':
    run()
