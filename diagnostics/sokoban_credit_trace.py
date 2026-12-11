"""Trace existing frozen Disco103 targets over complete successful episodes.

NumPy only. Replays the actual recorded actions to classify pushes/walks/loops;
never trains, samples new actions, changes rewards, or calls the environment.
Targets remain their original native28x64, frozen-checkpoint computations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ACTION_NAMES=('up','right','down','left')
DELTAS=((-1,0),(0,1),(1,0),(0,-1))
STAGES=('fixed_initial','fixed_matched50k','fixed_original50k','fixed_uniform200k')


def initial_board():
    walls=np.ones((10,10),bool);walls[2:7,2:7]=False
    return walls,{(3,5),(5,5)},(3,3),frozenset(((3,4),(5,4)))


def board_key(player,boxes):return (tuple(player),tuple(sorted(boxes)))


def move(walls,goals,player,boxes,action):
    dr,dc=DELTAS[int(action)];n=(player[0]+dr,player[1]+dc)
    if walls[n]:return player,boxes,'blocked'
    if n not in boxes:return n,boxes,'walk'
    dest=(n[0]+dr,n[1]+dc)
    if walls[dest] or dest in boxes:return player,boxes,'blocked'
    new=frozenset((set(boxes)-{n})|{dest})
    if new==goals:role='solving_push'
    elif n in goals and dest not in goals:role='push_off_goal'
    elif n not in goals and dest in goals:role='push_onto_goal'
    else:role='other_push'
    return n,new,role


def episode_states(actions):
    walls,goals,player,boxes=initial_board();states=[board_key(player,boxes)];roles=[]
    for index,action in enumerate(actions):
        assert boxes!=goals,'Recorded actions continue past first solve'
        player,boxes,role=move(walls,goals,player,boxes,action)
        states.append(board_key(player,boxes));roles.append(role)
    retained=[];path=[states[0]];locations={states[0]:0}
    for index,state in enumerate(states[1:]):
        if state in locations:
            place=locations[state]
            for removed in path[place+1:]:locations.pop(removed)
            path=path[:place+1];retained=retained[:place]
        else:
            retained.append(index);path.append(state);locations[state]=len(path)-1
    return states,roles,np.asarray(retained,np.int32),boxes==goals


def observations(states):
    walls,goals,_,_=initial_board();frames=[]
    fixed=np.zeros((10,10),np.uint8);fixed[walls]=1
    for g in goals:fixed[g]=2
    for player,boxes in states:
        variable=np.zeros((10,10),np.uint8);variable[player]=3
        for box in boxes:variable[box]=4
        # Released adapter channels: wall,goal,box,player (not one-hot tiles).
        frames.append(np.stack((fixed==1,fixed==2,variable==4,variable==3),-1).astype(np.float32))
    return np.stack([np.concatenate([frames[max(0,t-j)] for j in range(3,-1,-1)],-1)
                     for t in range(len(frames))])


def mean_stats(x):
    x=np.asarray(x,np.float64)
    if not x.size:return None
    return dict(n=int(x.size),mean=float(x.mean()),median=float(np.median(x)),
                fraction_positive=float((x>0).mean()),min=float(x.min()),max=float(x.max()))


def clustered(values,clusters=None,seed=90318):
    values=np.asarray(values,np.float64)
    if not len(values):return None
    rng=np.random.default_rng(seed)
    sampled=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    result=dict(**mean_stats(values),episode_bootstrap_95_ci=np.quantile(sampled,[.025,.975]).tolist())
    if clusters is not None:
        clusters=np.asarray(clusters,int)
        sums=np.bincount(clusters,weights=values,minlength=8)
        counts=np.bincount(clusters,minlength=8)
        picked=rng.integers(8,size=(10000,8));numerator=sums[picked].sum(1);denominator=counts[picked].sum(1)
        keep=denominator>0
        result.update(native_batch_groups=8,
            native_batch_cluster_bootstrap_95_ci=np.quantile(numerator[keep]/denominator[keep],[.025,.975]).tolist())
    return result


def analyze(folder,out):
    folder=Path(folder);out=Path(out)/folder.name;out.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'trajectories.npz',allow_pickle=False) as raw:
        data={k:raw[k] for k in raw.files}
    mask=data['first_episode_valid'];success=data['first_episode_success']
    chosen=lambda x:np.take_along_axis(x,data['actions'][...,None],-1)[...,0]
    pi=chosen(data['pi']);hat=chosen(data['pi_hat'])
    taken_q=chosen(data['q_raw'])
    lift=np.log(np.maximum(hat,1e-30))-np.log(np.maximum(pi,1e-30))
    summary=[];steps=[];role_values={};examples=[];matched={}
    for b in range(mask.shape[1]):
        length=int(mask[:,b].sum());actions=data['actions'][:length,b]
        states,roles,retained,solved=episode_states(actions)
        assert solved==bool(success[b]),(folder.name,b,solved,success[b])
        assert (roles[-1]=='solving_push')==bool(success[b])
        assert np.array_equal(data['rewards'][:length,b],np.r_[np.zeros(length-1),10.*success[b]])
        # Match decisions by full four-frame physical history, time and action.
        # Final targets also depend on future and batch context; these groups
        # compare descriptions conditional on eventual outcome, not causality.
        for t in range(length):
            history=tuple(states[max(0,t-j)] for j in range(3,-1,-1))
            key=(t,history,int(actions[t]))
            pair=matched.setdefault(key,([],[]));pair[int(success[b])].append(float(lift[t,b]))
        if not success[b]:continue
        take=lift[:length,b];retained_setup=retained[retained<length-1]
        removed=np.setdiff1d(np.arange(length),retained)
        row=dict(episode=b,length=length,action_sequence=[ACTION_NAMES[int(a)] for a in actions],
            loop_erased_length=int(len(retained)),
            whole_path_target_log_lift=float(take.sum()),
            setup_sum_target_log_lift=float(take[:-1].sum()),
            setup_mean_target_log_lift=float(take[:-1].mean()) if length>1 else None,
            final_push_target_log_lift=float(take[-1]),
            retained_setup_sum_target_log_lift=float(take[retained_setup].sum()),
            retained_setup_mean_target_log_lift=float(take[retained_setup].mean()) if len(retained_setup) else None,
            loop_erased_path_target_log_lift=float(take[retained].sum()),
            removed_loop_sum_target_log_lift=float(take[removed].sum()),
            retained_action_indices=retained.tolist())
        summary.append(row)
        for t in range(length):
            role_values.setdefault(roles[t],[]).append(float(take[t]))
            steps.append(dict(episode=b,step=t,steps_before_solve=length-1-t,
                action=int(actions[t]),action_name=ACTION_NAMES[int(actions[t])],role=roles[t],
                retained_after_loop_erasure=bool(t in retained),
                policy_probability=float(pi[t,b]),target_probability=float(hat[t,b]),
                target_logp_lift=float(take[t]),advantage=float(data['adv'][t,b]),
                q_target=float(data['q_target'][t,b]),taken_q=float(taken_q[t,b]),
                native_window=int(t//28),offset_in_window=int(t%28)))
        examples.append((length,b,states))
    fields=('whole_path_target_log_lift','setup_sum_target_log_lift','setup_mean_target_log_lift',
            'final_push_target_log_lift','retained_setup_sum_target_log_lift',
            'retained_setup_mean_target_log_lift','loop_erased_path_target_log_lift',
            'removed_loop_sum_target_log_lift')
    report=dict(case=folder.name,episodes=int(len(success)),successful_episodes=int(success.sum()),
        metrics={k:clustered([r[k] for r in summary if r[k] is not None],
                            [r['episode']//64 for r in summary if r[k] is not None]) for k in fields},
        action_role_descriptions={k:mean_stats(v) for k,v in role_values.items()},
        matched_success_failure=dict(groups=0),
        target_context='Original frozen native28x64 target outputs; checkpoint meta-state held fixed for each original window',
        interpretation='Summed target log lift is a path credit diagnostic, not the probability of a single deployable policy; targets depend on future context. Loop erasure labels a subset of actual actions, not an optimality proof.',
        optimizer_steps_taken=0)
    groups=[(key,v) for key,v in matched.items() if v[0] and v[1]]
    if groups:
        differences=np.asarray([np.mean(v[1])-np.mean(v[0]) for _,v in groups])
        weights=np.asarray([len(v[1]) for _,v in groups])
        report['matched_success_failure']=dict(groups=len(groups),
            success_transition_exposures=int(weights.sum()),
            unweighted_group_mean_lift_difference=float(differences.mean()),
            success_exposure_weighted_lift_difference=float(np.average(differences,weights=weights)),
            fraction_groups_higher_on_success=float((differences>0).mean()),
            caveat='Matched four-frame observation/action/time, conditional realized outcome; batch and future context differ. Groups are correlated; no IID confidence claim.')
    if examples:
        length,b,states=min(examples,key=lambda x:(x[0],x[1]))
        example=[r for r in steps if r['episode']==b]
        report['shortest_actual_success']=dict(episode=b,length=length,steps=example)
        np.savez_compressed(out/'shortest_success.npz',observations=observations(states),
            actions=data['actions'][:length,b],pi=data['pi'][:length,b],pi_hat=data['pi_hat'][:length,b])
    for name,rows in (('successful_episodes',summary),('successful_steps',steps)):
        (out/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
        if rows:
            with (out/(name+'.csv')).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CREDIT_TRACE',folder.name,'solves',len(summary),'setup',report['metrics']['setup_mean_target_log_lift'],
        'final',report['metrics']['final_push_target_log_lift'],flush=True)
    return report


def run(source='results/q_audit',out='results/sokoban_credit',stages=STAGES):
    root=Path(out);root.mkdir(parents=True,exist_ok=True);reports=[]
    for stage in stages:
        for seed in range(3):
            folder=Path(source)/f'{stage}__seed{seed}'
            if (folder/'trajectories.npz').exists():reports.append(analyze(folder,root))
    (root/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='results/q_audit')
    p.add_argument('--out',default='results/sokoban_credit');p.add_argument('--stages',nargs='+',default=list(STAGES))
    a=p.parse_args();run(a.source,a.out,a.stages)
