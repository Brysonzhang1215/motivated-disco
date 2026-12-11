"""Offline exact action ranking on the small fixed training board."""
from collections import deque
from pathlib import Path
import json

import numpy as np
from diagnostics.sokoban_credit_trace import initial_board, move, board_key, episode_states


def graph():
    walls, goals, player, boxes = initial_board()
    keys = [board_key(player,boxes)]
    indices = {keys[0]:0}
    parents = [[]]
    successors = []
    frontier = []
    for i,state in enumerate(keys):
        player, boxes = state
        if set(boxes) == goals:
            frontier.append(i)
            successors.append([i]*4)
            continue
        row = []
        for a in range(4):
            pos, updated, _ = move(walls,goals,player,frozenset(boxes),a)
            node = board_key(pos,updated)
            if node not in indices:
                indices[node] = len(keys)
                keys.append(node)
                parents.append([])
            j = indices[node]
            parents[j].append(i)
            row.append(j)
        successors.append(row)
    unreachable = 10**6
    distance = np.full(len(keys), unreachable, dtype=np.int32)
    distance[frontier] = 0
    queue = deque(frontier)
    while queue:
        dest = queue.popleft()
        for src in parents[dest]:
            if distance[src] == unreachable:
                distance[src] = distance[dest]+1
                queue.append(src)
    successors = np.asarray(successors)
    nonterminal = distance != 0
    np.testing.assert_array_equal(distance[nonterminal],np.minimum(unreachable,1+distance[successors[nonterminal]].min(axis=1)))
    assert distance[0] == 5
    return indices, successors, distance


def run():
    ids, transitions, distance = graph()
    reports = []
    for phase in ['fixed_initial','fixed_original50k','fixed_uniform200k']:
        for seed in range(3):
            folder = Path('results/q_audit') / f'{phase}__seed{seed}'
            with np.load(folder/'trajectories.npz') as data:
                actions = data['actions']
                valid = data['first_episode_valid']
                success = data['first_episode_success']
                states = np.zeros(actions.shape,dtype=int)
                physical = np.zeros(actions.shape[1], dtype=int)
                for t, taken in enumerate(actions):
                    states[t] = physical
                    physical = np.where(valid[t],transitions[physical,taken],physical)
                np.testing.assert_array_equal(distance[physical]==0,success)
                n = distance[states]
                available = (120-np.arange(len(actions)))[:,None]
                viable = valid & (n <= available)
                remaining = distance[transitions[states]]
                optimal = remaining == n[...,None]-1
                fatal = remaining > available[...,None]-1
                uniform = np.ones(4)/4
                pi, target = data['pi'], data['pi_hat']
                summaries = {}
                for name, mask in [('shortest',optimal), ('loses_solvability',fatal)]:
                    prob = (pi*mask).sum(-1)[viable]
                    desired = (target*mask).sum(-1)[viable]
                    summaries[name] = dict(policy_mean=float(prob.mean()), uniform_mean=float((uniform*mask).sum(-1)[viable].mean()),
                                           target_mean=float(desired.mean()), target_mean_minus_policy=float((desired-prob).mean()))
                reports.append(dict(stage=phase,seed=seed,episode_count=len(success),valid_decisions=int(valid.sum()),
                                    irrecoverable_fraction=float((valid & (n>=10**6)).sum()/valid.sum()),
                                    out_of_time_or_irrecoverable_fraction=float(1-viable.sum()/valid.sum()),
                                    viable_decisions=int(viable.sum()),actions=summaries))
    path = Path('results/sokoban_research/exact_action_credit.json')
    path.write_text(json.dumps(dict(reachable_states=len(ids),shortest_initial_solution=int(distance[0]),rows=reports),indent=2)+'\n')
    for r in reports:
        print(r['stage'],r['seed'],round(r['irrecoverable_fraction'],3),r['actions']['shortest'],flush=True)


if __name__ == '__main__':
    run()
