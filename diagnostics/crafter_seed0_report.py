"""Verify downloaded seed-zero results and summarize a user-paused comparison."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


ARMS = ('baseline','further','hybrid')
MILESTONES = [0,25_000,100_000,250_000,500_000,750_000,1_000_000]


def read(path):
    return json.loads(path.read_text())


def file_digest(path):
    h=sha256()
    with path.open('rb') as f:
        while chunk:=f.read(4<<20):
            h.update(chunk)
    return h.hexdigest()


def check_score(episodes, metrics):
    names=sorted(metrics['achievement_percent'])
    assert len(names)==22 and len(episodes)==metrics['episodes']
    assert all(sorted(e['achievements'])==names for e in episodes)
    rates=[100*sum(e['achievements'][k]>0 for e in episodes)/len(episodes) for k in names]
    assert all(math.isclose(metrics['achievement_percent'][k],r,abs_tol=1e-8) for k,r in zip(names,rates))
    assert math.isclose(math.expm1(sum(map(math.log1p,rates))/22),metrics['score'],abs_tol=1e-8)
    assert math.isclose(sum(e['native_return'] for e in episodes)/len(episodes),metrics['native_return'],abs_tol=1e-8)


def auc(milestones,key):
    return sum((b['moves']-a['moves'])*(a['development'][key]+b['development'][key])/2
               for a,b in zip(milestones,milestones[1:])) / milestones[-1]['moves']


def summarize(out):
    root=out.parent
    end=read(out/'verified-on-worker.json')
    assert end['seeds_with_training']==[0] and end['unstarted_seeds']==[1,2]
    assert read(out/'paused.json')==dict(completed_through_seed=0,next_seed=1,next_arm='baseline')
    assert (out/'exit-code').read_text().strip()==(out/'launcher-exit-code').read_text().strip()=='75'
    for rel,expected in end['files'].items():
        assert file_digest(out/rel)==expected,rel
    discovery={a:read(root/folder/'discovery.json') for a,folder in [('hybrid','pilot'),('further','external-discovery')]}
    for a,folder in [('hybrid','pilot'),('further','external-discovery')]:
        assert (root/folder/'archive.sha256').exists() and (root/folder/'discovery.pkl').is_file()
        d=discovery[a]
        assert (d['physical_moves'],d['windows'],d['lifetimes'])==(12_800_000,4096,256)
    assert discovery['further']['released_rule_digest']==discovery['hybrid']['released_rule_digest']
    protocol=read(out/'controlled-protocol.json')
    assert protocol['agent']['fresh_actions']==1_000_000 and protocol['seeds']==[0,1,2]
    results={}
    metrics={}
    repeats={}
    achieved={}
    counts={}
    for arm in ARMS:
        folder=out/arm/'seed-0'
        d=read(folder/'result.json')
        assert (folder/'archive.sha256').exists()
        assert (d['arm'],d['seed'],d['moves'],d['updates'])==(arm,0,1_000_000,17_826)
        assert d['initial_digest']!=d['policy_digest'] and [r['moves'] for r in d['milestones']]==MILESTONES
        assert d['rule_digest']==(discovery[arm]['rule_digest'] if arm!='baseline' else discovery['further']['released_rule_digest'])
        assert d['reward_digest']==(discovery['hybrid']['reward_digest'] if arm=='hybrid' else None)
        for split in ['training','heldout']:
            check_score(d[split+'_episodes'],d[split])
        q=read(out/'debug'/f'{arm}-repeat.json')
        assert q['policy_digest']==d['policy_digest'] and q['first']==d['heldout']
        assert [e['seed'] for e in q['episodes']]==[e['seed'] for e in d['heldout_episodes']]==list(range(4_000_000,4_000_128))
        check_score(q['episodes'],q['repeat'])
        for r in d['milestones']:
            assert r['development']['episodes']==16
        results[arm]=d
        repeats[arm]=q['repeat']
        counts[arm]=d['training']['episodes']
        metrics[arm]=dict(training_score=d['training']['score'],training_return=d['training']['native_return'],
            learning_score_auc=auc(d['milestones'],'score'),learning_return_auc=auc(d['milestones'],'native_return'),
            heldout_score=d['heldout']['score'],heldout_return=d['heldout']['native_return'],
            repeat_score=q['repeat']['score'],repeat_return=q['repeat']['native_return'])
        achieved[arm]=d['heldout']['achievement_percent']
    assert len({d['initial_digest'] for d in results.values()})==1
    debug=out/'debug'
    ordered=read(debug/'ordered.json')
    native=read(debug/'native-order.json')
    probe=read(debug/'signals-with-constant.json')
    final=read(debug/'final-replay.json')
    assert probe['initial_policy_digest']==results['baseline']['initial_digest']
    assert all(final[a]['policy_digest']==results[a]['policy_digest'] for a in ARMS)
    assert ordered['policy_digest']==native['policy_digest']==results['baseline']['policy_digest']
    delta={k:metrics['hybrid'][k]-metrics['further'][k] for k in metrics['hybrid']}
    package=dict(seed=0,discovery_actions_per_trained_rule=12_800_000,fresh_actions_per_agent=1_000_000,
                 verified_fresh_updates_per_agent=17_826,training_episode_counts=counts,metrics=metrics,
                 hybrid_minus_further=delta,heldout_achievement_percent=achieved,remaining_seeds=[1,2])
    (out/'seed-0-comparison.json').write_text(json.dumps(package,indent=2,allow_nan=False)+'\n')
    labels={'training_score':'Training achievement score','training_return':'Training external return per episode',
            'learning_score_auc':'Development achievement score, area per action','learning_return_auc':'Development external return, area per action',
            'heldout_score':'Held-out achievement score','heldout_return':'Held-out external return per episode',
            'repeat_score':'Held-out achievement score, repeat','repeat_return':'Held-out external return, repeat'}
    lines=['# Crafter pilot, seed 0','',
           'All three fresh agents completed 1,000,000 actions and 17,826 learner updates from identical initial policy weights. Both discovered rules used 12.8M Crafter actions each. Seeds 1 and 2 are paused before training. The primary outcome is the achievement score across completed fresh-agent training episodes.','',
           '| Measure | Original Disco103 | Further-trained Disco103 | Motivated Disco | Hybrid minus further-trained |',
           '|---|---:|---:|---:|---:|']
    for k,label in labels.items():
        lines.append('| '+label+' | '+' | '.join(f'{metrics[a][k]:.3f}' for a in ARMS)+f' | {delta[k]:+.3f} |')
    lines+=['','External return is the native Crafter reward per completed episode. The learning-speed measures integrate the seven development checkpoints on 16 worlds and divide by 1M actions. Both held-out passes used the same 128 world and action-sampling seeds and the saved policy parameters. This pilot currently has one fresh-agent seed and one discovery seed.','',
            '## Findings from the frozen checkpoints','']
    gen=probe['generated']
    groups=gen['by_native_reward']
    r=final['hybrid']
    lines += [f"The learned reward ranged from {gen['quantiles'][0]:.3f} to {gen['quantiles'][-1]:.3f} (mean {gen['mean']:.3f}, SD {gen['sd']:.3f}) across {probe['valid_physical_transitions']:,} physical transitions from the untrained seed-0 policy on eight diagnostic worlds. Its correlation with immediate external reward was {gen['native_correlation']:+.3f}. The hybrid’s final replay buffer contained {r['physical_transitions']:,} physical transitions, with mean learned reward {r['reward_mean']:.3f}, SD {r['reward_sd']:.3f}, and {100*r['negative_reward_fraction']:.1f}% negative rewards.",'',
            f"On the diagnostic trajectories, {groups['positive']['count']} positive native-reward transitions averaged {groups['positive']['mean_generated']:.3f} learned reward. The {groups['zero']['count']:,} zero-reward transitions averaged {groups['zero']['mean_generated']:.3f}, and {groups['negative']['count']} negative-reward transitions averaged {groups['negative']['mean_generated']:.3f}. Instantaneous reward correlation alone cannot establish the lifetime effect of the generator.",'',
            f"Replacing the learned reward with its 28-slot window mean changed the frozen hybrid rule’s target action probabilities by {100*probe['hybrid_target_tv_vs_window_mean_reward']:.2f} percentage points of total variation on average. Replacing it with zero changed them by {100*probe['policy_targets']['hybrid']['zero_reward_tv']:.2f} points. Total variation measures probability mass redistributed across the 17 actions. This diagnostic used identical trajectories and the initial agent, and did not train an additional agent.",'',
            f"The further-trained rule moved {100*probe['further_rule_relative_l2_change']:.2f}% of the released parameter norm. On common native trajectories, its action targets differed from the released rule by {100*probe['original_further_target_tv']:.2f} percentage points of total variation. Zeroing the native rewards changed targets by {100*probe['policy_targets']['original']['zero_reward_tv']:.2f} points for the original and {100*probe['policy_targets']['further']['zero_reward_tv']:.2f} for the further-trained rule. These probes verify that both rules respond to reward. They do not identify the cause of the observed return difference.",'',
            f"The reward-channel audit checked {probe['replay_windows_checked']} native and generated replay windows against the source transitions, including {probe['masked_reset_slots']} reset slots. The final optimizer checkpoints contained the saved policies that produced the results.",'',
            f"Native Crafter samples an index into a set-derived creature list when choosing an object to despawn. Two native passes using the same policy and seeds reproduced {native['equal_episode_records'][-1]} of 16 episode records exactly. Sorting only those candidates by position in an isolated diagnostic reproduced {ordered['identical_episode_records']} of 16 records. All three training runs and both reported held-out passes used unmodified native ordering.",'',
            'A targeted follow-up would hold the frozen hybrid rule fixed and train matched fresh agents with either generated rewards or a constant reward set from a separate calibration sample. That would test whether transition-specific reward variation improves learning beyond the average reward offset. Such an ablation and replication across seeds remain outstanding.','',
            '## Held-out achievement unlocks','',
            'Each cell gives the percentage of the 128 first-pass episodes in which the agent unlocked that achievement at least once.','',
            '| Achievement | Original | Further-trained | Motivated |','|---|---:|---:|---:|']
    # Report observed behavior before the per-achievement table.
    spot=lines.index('## Held-out achievement unlocks')
    behavior_lines=['## Behavior at the end of seed 0','',
                    '| Measure | Original | Further-trained | Motivated |','|---|---:|---:|---:|']
    def behavior_row(label, values):
        behavior_lines.append('| '+label+' | '+' | '.join(values)+' |')
    behavior_row('Mean length of first-pass held-out episodes (actions)',[
        f"{sum(e['moves'] for e in results[a]['heldout_episodes'])/128:.1f}" for a in ARMS])
    behavior_row('Distinct achievement types unlocked on held-out worlds (of 22)',[
        str(sum(v>0 for v in achieved[a].values())) for a in ARMS])
    behavior_row('Final replay behavior-policy entropy (nats, maximum 2.833)',[
        f"{final[a]['behavior_entropy_nats']:.3f}" for a in ARMS])
    most_frequent=[max(final[a]['action_percent'].items(),key=lambda item:item[1]) for a in ARMS]
    behavior_row('Most frequent action in final replay',[
        f"{name} ({pct:.1f}%)" for name,pct in most_frequent])
    behavior_lines+=['',f"On the sampled replay states, Original Disco103’s average action-distribution entropy was {final['baseline']['behavior_entropy_nats']:.5f} nats. Further-trained Disco103 reached {final['further']['behavior_entropy_nats']:.5f} and the hybrid reached {final['hybrid']['behavior_entropy_nats']:.5f}, close to the uniform 17-action value of {math.log(17):.5f}. Both Crafter-trained rules therefore produced nearly uniform action selection at the end of seed 0. The same behavior in the external-reward control leaves its cause open."]
    lines[spot:spot]=behavior_lines+['']
    for name in sorted(achieved['baseline']):
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(f'{achieved[a][name]:.2f}%' for a in ARMS)+' |')
    (out/'SEED0_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(verified=True,metrics=metrics,hybrid_minus_further=delta)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
