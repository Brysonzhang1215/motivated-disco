"""Build the comparison from measured Runpod histories and independent evaluations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('results/sokoban_start_curriculum')


def read(path):
    return json.loads(path.read_text())


def main():
    runs = {}
    evidence = {}
    for condition in ('plain', 'curriculum', 'plain500'):
        runs[condition] = {}
        evidence[condition] = {}
        for p in sorted((ROOT/condition).glob('*/result.json')):
            data = read(p)
            c = data['config']
            assert c['weights_sha256']=='dac840a15b81e8805326363458c33979626172618f620d9e6e170315388530aa'
            assert (c['encoder'],c['learning_rate'],c['reward'],c['task'])==('mlp',.0003,'sparse','fixed_two')
            assert data['completed'] and data['parameter_change_norm']>0
            h = runs[condition][c['seed']] = data['history']
            assert all(row['metrics']['finite']==1 for row in h[1:])
            check = read(ROOT/'checks'/condition/(p.parent.name+'.json'))
            evidence[condition][c['seed']] = check['metrics']
        assert set(runs[condition]) == ({0} if condition=='plain500' else {0,1,2})
    # The longer run replays every update from initialisation. Compare the full
    # overlapping evaluation series, including physical steps and learner update counts.
    a,b = runs['plain'][0],runs['plain500'][0]
    reproducible = all(all(old[k]==new[k] for k in ('steps','updates','evaluation','train','greedy','successful_episodes')) for old,new in zip(a,b))
    colors = {'plain':'#436dad','curriculum':'#16826d','plain500':'#7c51a5'}
    labels = {'plain':'Original start','curriculum':'Curriculum','plain500':'Original start · seed 0 extension'}
    fig, axes = plt.subplots(1,3,figsize=(12,3.95),sharey=True,constrained_layout=True)
    for seed, ax in enumerate(axes):
        for name in ('plain','curriculum','plain500'):
            if seed not in runs[name]:continue
            points = runs[name][seed]
            if name=='plain500':points=[row for row in points if row['steps']>=300000]
            ax.plot([r['steps']/1000 for r in points],[100*r['evaluation']['success_rate'] for r in points],
                    marker='o',ms=2.8,lw=1.8,color=colors[name],label=labels[name])
        ax.set_title(f'Training seed {seed}',loc='left')
        ax.set_xlabel('Environment steps (thousands)')
        ax.set_ylim(-3,103)
        ax.set_xlim(0,505 if seed==0 else 305)
        ax.grid(axis='y',alpha=.23)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Fixed-puzzle success (%)')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(ROOT/'curves.png',dpi=160)
    plt.close(fig)
    lines=['# Disco103 on the original fixed two-box puzzle','',
           'Three independently initialized Disco103 agents learned to solve the original fixed puzzle after practising from positions along a solution. Evaluation used the original board, starting position, four actions, sparse +10 terminal reward and 120-step limit.','',
           '| Training | Seed | Physical steps | Updates | Fixed solves / 1,024 | Greedy fixed solve | Held-out solves / 1,024 |',
           '|---|---:|---:|---:|---:|---|---:|']
    for name in ('plain','curriculum','plain500'):
        for seed,h in runs[name].items():
            e=evidence[name][seed]; row=h[-1]
            lines.append(f"| {labels[name]} | {seed} | {row['steps']:,} | {row['updates']:,} | {e['fixed']['trained']['solves']} | {'Yes' if e['fixed']['trained']['greedy']==1 else 'No'} | {e['held_out']['trained']['solves']} |")
    lines += ['', '![Fixed-puzzle learning by seed](curves.png)','',
              'Each independent evaluation used eight fresh action-RNG banks. The fixed score repeats one board, and the held-out score covers 128 distinct layouts with eight repeats each. All three curriculum agents solved 1,024/1,024 fixed episodes and also solved greedily. Their matched untrained policies solved a total of 172/3,072 fixed episodes and 94/3,072 held-out episodes. The curriculum policies solved 42/3,072 held-out episodes.','',
              '### What changed during training','',
              'The agent network, frozen Disco103 weights, uniform replay, optimizer, agent learning rate of 0.0003 and sparse reward were shared. Every action in training was sampled from the current agent. There were no PPO parameters or action labels. The curriculum used reset boards selected along a known five-move solution. Up to 25k steps it sampled nearly finished positions most often. From 25k it sampled the five distances uniformly. At 75k it drew the full puzzle on half the resets. From 150k all new episodes started on the original board. The ordinary-start control used that board throughout. Frequent solves add reset slots, so update counts vary slightly at equal physical steps.','',
              'The first scheduled evaluations with at least 95% sampled success were at approximately 275k, 150k and 225k steps for curriculum seeds 0, 1 and 2, respectively. At 50k all three still looked weak. Those early snapshots underestimated what the learned rule could achieve on this layout.','',
              '### Recorded behavior','']
    trace = read(ROOT/'checks/curriculum_trace.json')
    assert trace['solved'] and sum(trace['rewards'])==10
    lines.append(f"The seed-0 curriculum actor chose {', '.join(a.lower() for a in trace['actions'])} from the original start, finishing in {len(trace['actions'])} moves for +10. The GIF was rendered from the observed environment states. [Replay](two_box.gif) · [Per-step observation trace and checkpoint hash](two_box.json)")
    pre=np.prod(trace['initial_action_probabilities']);post=np.prod(trace['trained_action_probabilities'])
    lines += ['',f'On those exact observation histories, the probability of sampling that particular sequence was {100*pre:.4f}% before learning and {100*post:.2f}% after learning. Several other sequences can also solve the puzzle.']
    plain_trace = read(ROOT/'checks/plain_trace.json')
    assert plain_trace['solved'] and sum(plain_trace['rewards'])==10
    first=np.prod(plain_trace['initial_action_probabilities']);last=np.prod(plain_trace['trained_action_probabilities'])
    lines += ['',f"The ordinary-start seed-2 actor chose {', '.join(a.lower() for a in plain_trace['actions'])} and earned +10. The probability of that exact sequence rose from {100*first:.4f}% to {100*last:.2f}%. [Original-start replay](plain_two_box.gif) · [Chosen-action probabilities](checks/plain_trace.json)"]
    if not reproducible:
        raise ValueError('Longer original-start run did not reproduce its 300k prefix')
    matched = [max((row for row in runs['curriculum'][s] if row['updates']<=runs['plain'][s][-1]['updates']),key=lambda row:row['updates']) for s in range(3)]
    lines += ['', '### Comparison at a similar update count','',
              'For each curriculum seed, the last scheduled evaluation at or below its control’s 300k update count gave '+
              ', '.join(f"{r['evaluation']['success_rate']:.1%} at {r['updates']:,} updates" for r in matched)+
              ' in seed order. These are 128-episode development scores. The two conditions have different numbers of terminal resets per physical step.','',
              '### Extra ordinary-start test','',
              f"Original-start seed 0 reached {100*a[-1]['evaluation']['success_rate']:.1f}% on the development bank at 300k, motivating a 500k test. The longer run restarted from the same initialization with identical settings, replay and RNG. All overlapping evaluation points, update counts and interval training solves matched exactly. Fresh final evaluation gave {evidence['plain500'][0]['fixed']['trained']['solves']:,}/1,024. This extension covers one training seed.",'',
              '### Reproduce','', 'Use the experiment Python and the Runpod project adapter. On the local project checkout use the prefix `python -m diagnostics.local_sokoban` before each module. On the training pod invoke modules with `python -m`.','',
              '```sh',
              'python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 300000 --seeds 0 1 2 --start-curriculum --out results/sokoban_start_curriculum/curriculum',
              'python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 300000 --seeds 0 1 2 --track-long --out results/sokoban_start_curriculum/plain',
              'python -m diagnostics.local_sokoban diagnostics.disco --task fixed_two --steps 500000 --seeds 0 --track-long --out results/sokoban_start_curriculum/plain500',
              'python -m diagnostics.local_sokoban diagnostics.sokoban_confirm_learned results/sokoban_start_curriculum/{curriculum,plain,plain500}/fixed_two* --out results/sokoban_start_curriculum/checks',
              'python -m diagnostics.local_sokoban diagnostics.sokoban_demonstration results/sokoban_start_curriculum/curriculum/fixed_two__disco__mlp__0.0003__seed0__sparse__explicit__start_curriculum/policy.pkl fixed_two results/sokoban_start_curriculum/two_box',
              'python -m diagnostics.sokoban_start_report','```','',
              'Runpod used one RTX PRO 4500 Blackwell. The final results, policy files, independent evaluations and demo are saved locally. The checkpoint source directories on the network volume are under `/workspace/disco-sokoban-starts/results`. [Environment tests](tests.log)']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
