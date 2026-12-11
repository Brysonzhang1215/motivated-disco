"""Train and compare paired fresh policies with lossless native pixel replay."""
from collections import deque
from pathlib import Path
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from disco_rl import types

from disco_experiments.agents import load_disco103
from disco_experiments.crafter_native import actor_fn, collect, normalized, pack, score
from disco_experiments.crafter_pilot import atomic, build, digest, model_for, restore
from disco_experiments.intrinsic import zero_memory


class Replay:
    def __init__(self, capacity, streams, length):
        self.data = deque(maxlen=capacity)
        self.pending = [[] for _ in range(streams)]
        self.length = length

    def add(self, lanes, generated):
        for i, lane in enumerate(lanes):
            if generated is not None:
                labels = generated[-(len(lane)-1):,i]
                lane = [lane[0], *(r._replace(reward=float(v)) for r,v in zip(lane[1:],labels,strict=True))]
            pending = self.pending[i]
            if pending:
                np.testing.assert_array_equal(pending[-1].frame,lane[0].frame)
                # Use the behaviour that actually took the boundary action.
                pending[-1] = lane[0]._replace(reward=pending[-1].reward)
                pending.extend(lane[1:])
            else:
                pending.extend(lane)
            while len(pending)>self.length:
                batch = pack([pending[:self.length+1]])
                self.data.append((batch.observations['observation'][:,0],batch.actions[:,0],
                                  batch.rewards[:,0],batch.discounts[:,0],batch.logits[:,0]))
                del pending[:self.length]

    def __getstate__(self):
        # One RGB frame arrives per native step. Store the initial full stack and
        # each new frame. Reconstruct episode starts from the saved LAST mask.
        state = self.__dict__.copy()
        packed = []
        for pixels, actions, rewards, discounts, logits in self.data:
            raw = pixels[0].tobytes() + pixels[1:, ..., -3:].tobytes()
            packed.append((zlib.compress(raw, 1), actions, rewards, discounts, logits))
        state.pop('data')
        state.update(packed=packed, capacity=self.data.maxlen)
        return state

    def __setstate__(self, state):
        if 'packed' not in state:
            self.__dict__.update(state)
            return
        state = state.copy()
        packed = state.pop('packed')
        self.data = deque(maxlen=state.pop('capacity'))
        self.__dict__.update(state)
        for compressed, actions, rewards, discounts, logits in packed:
            raw = np.frombuffer(zlib.decompress(compressed), np.uint8)
            pixels = np.empty((len(actions),64,64,12), np.uint8)
            pixels[0] = raw[:49152].reshape(64,64,12)
            for t, new in enumerate(raw[49152:].reshape(-1,64,64,3), 1):
                if discounts[t-1]:
                    pixels[t, ..., :9] = pixels[t-1, ..., 3:]
                    pixels[t, ..., 9:] = new
                else:
                    pixels[t] = np.concatenate([new]*4, axis=-1)
            self.data.append((pixels, actions, rewards, discounts, logits))

    def sample(self, count, rng):
        picks=rng.integers(len(self.data),size=count)
        pix,act,rew,disc,log=[np.stack(field,axis=1) for field in
                              zip(*(self.data[k] for k in picks),strict=True)]
        return types.ActorRollout(observations={'observation':pix},actions=act,rewards=rew,
                                  discounts=disc,logits=log,states={},agent_outs={'logits':log})


def heldout(params, predict, worlds, count, seed, base=4_000_000):
    episodes=[]
    for start in range(0,count,len(worlds)):
        active_worlds=worlds[:min(len(worlds),count-start)]
        generators=[np.random.default_rng(np.random.SeedSequence([99_000,seed,base+start+i]))
                    for i in range(len(active_worlds))]
        for i,w in enumerate(active_worlds):
            w.initialize(base+start+i)
        while any(not w.last for w in active_worlds):
            logits=np.asarray(predict(params,np.stack([w.frame for w in active_worlds])))
            actions=[int((row+generators[i].gumbel(size=row.shape)).argmax())
                     for i,row in enumerate(logits)]
            live=[(i,w) for i,w in enumerate(active_worlds) if not w.last]
            for i,w in live:
                w.send_action(actions[i])
            for _,w in live:
                w.receive()
        episodes.extend(w.episodes[0] for w in active_worlds)
    return episodes


def transfer(c,out,worlds,arm,development=None,*,folder=None,discovery_dir=None):
    if isinstance(arm,bool):
        arm='hybrid' if arm else 'baseline'
    if arm not in ('baseline','further','hybrid'):
        raise ValueError(f'Unexpected arm {arm}')
    hybrid=arm=='hybrid'
    folder=out/arm if folder is None else folder
    folder.mkdir(parents=True,exist_ok=True)
    target=c['fresh_actions']
    a=build(c,hybrid)
    seed=c['training_seed']
    key=jax.random.PRNGKey(seed)
    initial_state=jax.jit(a.initial_learner_state)(key)
    initial_hash=digest(initial_state.params)
    rule=load_disco103()
    relabel=None
    generator_hash=None
    if arm!='baseline':
        directory=discovery_dir if discovery_dir is not None else out
        discovery=restore(directory/'discovery.pkl')
        if discovery['lifetimes']!=c['lifetimes']:
            raise ValueError(f'Incomplete {arm} discovery')
        rule=discovery['models'].rule.params
        if arm=='further' and hasattr(discovery['models'],'reward'):
            raise ValueError('The further-trained control must use the native-reward checkpoint')
    if hybrid:
        rewards=discovery['models'].reward.params
        generator_hash=digest(rewards)
        model=model_for(a,c)
        relabel=jax.jit(lambda raw,memory: model.reward.apply(rewards,normalized(raw),memory))
    rule_hash=digest(rule)
    predict=actor_fn(a)
    @jax.jit
    def learn(learner,batch,key):
        learner,_,logs=a.learner_step(key,normalized(batch),learner,{},rule,is_meta_training=False)
        return learner,logs['global_update_norm']

    checkpoint=folder/'training.pkl'
    rng=np.random.default_rng(23_000+seed)
    sampler=np.random.default_rng(17_000+seed)
    memory=zero_memory(len(worlds),c['hidden_size'])
    learner=initial_state
    updates=moves=0
    rows=[]
    episodes=[]
    pending_seeds=[2_000_000+seed*10+i for i in range(len(worlds))]
    replay=Replay(c['replay_capacity'],len(worlds),c['rollout_length'])
    saved=None
    if checkpoint.exists():
        saved=restore(checkpoint)
        if (saved['rule_hash']!=rule_hash or saved['initial_hash']!=initial_hash
                or saved.get('generator_hash',generator_hash)!=generator_hash):
            raise ValueError('Wrong training checkpoint')
        learner,key,memory=jax.device_put((saved['learner'],saved['key'],saved['memory']))
        replay, moves, updates, rows, episodes=(saved[k] for k in ('replay','moves','updates','rows','episodes'))
        rng.bit_generator.state=saved['rng']
        sampler.bit_generator.state=saved['sampler']
    for i,w in enumerate(worlds):
        w.initialize(pending_seeds[i], saved['worlds'][i] if saved else None)
        w.episodes.clear()
    del saved
    tick=c['actions_per_update']
    assert target%len(worlds)==tick%len(worlds)==0
    def save():
        atomic(checkpoint,dict(rule_hash=rule_hash,initial_hash=initial_hash,generator_hash=generator_hash,moves=moves,updates=updates,
               rows=rows,episodes=episodes,replay=replay,rng=rng.bit_generator.state,
               sampler=sampler.bit_generator.state,worlds=[w.snapshot() for w in worlds],
               **dict(zip(('learner','key','memory'),jax.device_get((learner,key,memory)),strict=True))), True)
    def milestone():
        row=dict(moves=moves,updates=updates,training=score(episodes) if episodes else None)
        if development:
            dev=heldout(learner.params,predict,development,16,seed,base=3_000_000)
            row['development']=score(dev)
        rows.append(row)
        atomic(folder/'progress.json',rows)
    if not rows:
        milestone()
    next_save=(moves//50000+1)*50000
    watch=time.monotonic()
    sample_start=watch
    sample_moves=moves
    timings=[]
    while moves<target:
        next_tick=min((moves//tick+1)*tick,target)
        next_mark=min(v for v in c['milestones'] if v>moves)
        boundary=min(next_tick,next_mark)
        n=(boundary-moves)//len(worlds)
        assert n>0 and moves+n*len(worlds)==boundary
        lanes=collect(worlds,predict,learner.params,rng,physical=np.full(len(worlds),n))
        labels=None
        if hybrid:
            labels,memory=relabel(pack(lanes,multiple=8),memory)
            labels=np.asarray(labels)
        replay.add(lanes,labels)
        for w in worlds:
            episodes.extend(w.episodes)
            w.episodes.clear()
        moves=boundary
        assert sum(w.moves for w in worlds)==moves
        if moves>=c['first_update'] and (moves-c['first_update'])%tick==0:
            if len(replay.data)<c['replay_batch']:
                raise RuntimeError('Warmup ended before replay was ready')
            key,lk=jax.random.split(key)
            learner,norm=learn(learner,replay.sample(c['replay_batch'],sampler),lk)
            if not np.isfinite(float(norm)): raise FloatingPointError(arm)
            updates+=1
            if updates in (1,2,10) or updates%200==0:
                print(arm,moves,updates,'elapsed',time.monotonic()-watch,flush=True)
        if c.get('calibrate') and updates and updates%20==0 and moves>sample_moves:
            now=time.monotonic()
            timings.append(dict(moves=moves-sample_moves,seconds=now-sample_start))
            atomic(folder/'timing.json',timings)
            sample_start,sample_moves=now,moves
        if moves in c['milestones']:
            milestone()
        if moves>=next_save or moves==target:
            save()
            next_save=(moves//50000+1)*50000
    assert updates==1+(target-c['first_update'])//tick
    atomic(folder/'policy.pkl',jax.device_get(learner.params),True)
    final_hash=digest(learner.params)
    if initial_hash==final_hash: raise ValueError('No policy update')
    loaded=restore(folder/'policy.pkl')
    assert digest(loaded)==final_hash
    assert digest(rule)==rule_hash
    if hybrid and digest(rewards)!=generator_hash:
        raise RuntimeError('Frozen generator was modified')
    bank=heldout(loaded,predict,worlds,c['heldout_worlds'],seed,base=c.get('evaluation_base',4_000_000))
    atomic(folder/'result.json',dict(arm=arm,seed=seed,moves=moves,updates=updates,
           initial_digest=initial_hash,policy_digest=final_hash,rule_digest=rule_hash,
           reward_digest=generator_hash,learning_reward="generated" if hybrid else "native",
           training=score(episodes),heldout=score(bank),heldout_episodes=bank,
           training_episodes=episodes,milestones=rows))


def compare(c,out,worlds=None):
    import json
    control,hybrid=[json.loads((out/arm/'result.json').read_text()) for arm in ('baseline','hybrid')]
    assert control['initial_digest']==hybrid['initial_digest']
    assert control['moves']==hybrid['moves']==c['fresh_actions']
    assert control['updates']==hybrid['updates']
    for arm,d in [('baseline',control),('hybrid',hybrid)]:
        params=restore(out/arm/'policy.pkl')
        assert digest(params)==d['policy_digest']
        if worlds:
            scorer=actor_fn(build(c,arm=='hybrid'))
            repeated=heldout(params,scorer,worlds,c['heldout_worlds'],c['training_seed'])
            if repeated!=d['heldout_episodes']:
                raise ValueError(f'Held-out evaluation failed to reproduce for {arm}')
        for split in ('training','heldout'):
            assert score(d[split+'_episodes'])==d[split]
    assert [e['seed'] for e in control['heldout_episodes']]==[e['seed'] for e in hybrid['heldout_episodes']]
    result={split:{metric:dict(disco103=control[split][metric],motivated=hybrid[split][metric],
            difference=hybrid[split][metric]-control[split][metric]) for metric in ('score','native_return')}
            for split in ('training','heldout')}
    atomic(out/'comparison.json',result)
    if worlds:
        lines=['# Crafter pilot comparison','',
               'One paired training seed and one discovered Motivated Disco rule. Both fresh agents started with identical policy weights and used 1,000,000 native actions and 17,826 learner updates each. Discovery used 12,800,000 actions. Held-out evaluation reloaded each saved policy and reproduced the episode records on the same 128 new worlds.','',
               '| Measure | Disco103 | Motivated Disco | Hybrid minus control |','|---|---:|---:|---:|']
        for split,title in [('training','Training'),('heldout','Held-out')]:
            for metric,unit in [('score','achievement score (%)'),('native_return','mean native return')]:
                v=result[split][metric]
                lines.append(f"| {title} {unit} | {v['disco103']:.3f} | {v['motivated']:.3f} | {v['difference']:+.3f} |")
        lines+=['','Achievement rates below are percentages of episodes with at least one unlock. The primary outcome is the training achievement score at one million actions. A single seed pair describes this run.','',
                '| Achievement | Disco103 training | Motivated training | Disco103 held-out | Motivated held-out |','|---|---:|---:|---:|---:|']
        for name in sorted(control['training']['achievement_percent']):
            vals=[f"{d[split]['achievement_percent'][name]:.2f}" for split in ('training','heldout') for d in (control,hybrid)]
            lines.append('| '+name+' | '+' | '.join(vals)+' |')
        (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2),flush=True)
