"""Two-box reverse-generated curriculum on Boxoban walls; not a paper benchmark.

Oracle actions prove solvability only; policy observations/rewards contain no
oracle, level identifier or distance-to-goal signal. Wall layouts are disjoint.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from disco_experiments.sokoban_env import parse_file

DIRECTIONS=((-1,0),(0,1),(1,0),(0,-1))


def reverse_puzzle(fixed,rng):
    goals=np.argwhere(fixed==2)
    for attempt in range(200):
        targets={tuple(p) for p in goals[rng.choice(len(goals),2,replace=False)]}
        boxes=set(targets)
        floor=[tuple(p) for p in np.argwhere(fixed!=1) if tuple(p) not in boxes]
        player=floor[int(rng.integers(len(floor)))];reverse=[]
        for _ in range(int(rng.integers(32,81))):
            choices=[]
            for action,(dr,dc) in enumerate(DIRECTIONS):
                dest=(player[0]+dr,player[1]+dc)
                if not (0<=dest[0]<10 and 0<=dest[1]<10): continue
                if fixed[dest]==1 or dest in boxes: continue
                behind=(player[0]-dr,player[1]-dc)
                choices.append((action,dest,behind,behind in boxes))
            if not choices: break
            pulls=[x for x in choices if x[3]]
            options=pulls if pulls and rng.random()<.85 else choices
            action,dest,behind,pull=options[int(rng.integers(len(options)))]
            if pull: boxes.remove(behind);boxes.add(player)
            player=dest;reverse.append(action)
        if boxes&targets or len(reverse)<8: continue
        b=sorted(boxes);g=sorted(targets)
        def distance(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
        lower_bound=min(distance(b[0],g[0])+distance(b[1],g[1]),distance(b[0],g[1])+distance(b[1],g[0]))
        if lower_bound<4: continue
        new_fixed=np.where(fixed==2,0,fixed).astype(np.uint8);variable=np.zeros_like(new_fixed)
        for p in targets: new_fixed[p]=2
        for p in boxes: variable[p]=4
        variable[player]=3
        actions=np.array([(a+2)%4 for a in reverse[::-1]],np.int32)
        return new_fixed,variable,actions,int(lower_bound),attempt+1
    return None


def prepare(directory='data/two_box',train_count=256,valid_count=128,source='data/boxoban'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    dataset=directory/'levels.npz';manifest_path=directory/'manifest.json'
    if dataset.exists() and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        assert manifest['train_count']==train_count and manifest['valid_count']==valid_count
        assert hashlib.sha256(dataset.read_bytes()).hexdigest()==manifest['dataset_sha256']
        with np.load(dataset) as archive: arrays={k:archive[k] for k in archive.files}
        return {s:(arrays[s+'_fixed'],arrays[s+'_variable']) for s in ['train','valid']},manifest
    arrays={};seen_walls=set();splits={}
    for split,count,seed in [('train',train_count,31726),('valid',valid_count,31727)]:
        path=Path(source)/f'{split}_000.txt';records=parse_file(path)
        rng=np.random.default_rng(seed);chosen=[]
        for index in rng.permutation(len(records)):
            level_id,fixed,_=records[index]
            wall_hash=hashlib.sha256((fixed==1).tobytes()).hexdigest()
            if wall_hash in seen_walls: continue
            puzzle=reverse_puzzle(fixed,rng)
            if puzzle is None: continue
            seen_walls.add(wall_hash);chosen.append((level_id,wall_hash,puzzle))
            if len(chosen)==count: break
        if len(chosen)!=count: raise RuntimeError(f'Only {len(chosen)} suitable disjoint layouts for {split}')
        arrays[split+'_fixed']=np.stack([x[2][0] for x in chosen])
        arrays[split+'_variable']=np.stack([x[2][1] for x in chosen])
        actions=np.full((count,80),-1,np.int32);lengths=[]
        for i,(_,_,puzzle) in enumerate(chosen): actions[i,:len(puzzle[2])]=puzzle[2];lengths.append(len(puzzle[2]))
        arrays[split+'_oracle_actions']=actions;arrays[split+'_oracle_lengths']=np.asarray(lengths,np.int32)
        splits[split]=dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_level_ids=[x[0] for x in chosen],wall_hashes=[x[1] for x in chosen],seed=seed,
            minimum_push_lower_bound=min(x[2][3] for x in chosen),mean_oracle_length=float(np.mean(lengths)),
            max_oracle_length=max(lengths))
    np.savez_compressed(dataset,**arrays)
    manifest=dict(task='Two-box reverse-generated Sokoban curriculum; NOT the official four-box benchmark',
        train_count=train_count,valid_count=valid_count,num_boxes=2,episode_limit=120,
        construction='Reverse legal pushes; both boxes off-target; assignment Manhattan lower bound>=4 pushes; solution<=80 steps',
        split_policy='Disjoint wall layouts across train/validation; fixed seeds for every agent',
        oracle_policy='Validation only; never exposed to the policy or reward',
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),splits=splits)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    return {s:(arrays[s+'_fixed'],arrays[s+'_variable']) for s in ['train','valid']},manifest


if __name__=='__main__':
    _,m=prepare();print(json.dumps({k:v for k,v in m.items() if k!='splits'},indent=2),flush=True)
