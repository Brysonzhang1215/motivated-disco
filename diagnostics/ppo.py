"""Plain on-policy clipped PPO control on the identical sparse Sokoban adapter."""
import argparse
import pickle
import time
from pathlib import Path
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
from diagnostics.env import DiagnosticEnv,boards_for
from diagnostics.common import save,entropy,kl,finite,evaluator,host

def gae(rewards,values,next_values,done,valid,gamma=.997,lambda_=.95):
    def step(carry,x):
        r,v,nv,d,m=x
        adv=m*(r+gamma*(1-d)*nv-v+gamma*lambda_*(1-d)*carry)
        return adv,adv
    _,a=jax.lax.scan(step,jnp.zeros(rewards.shape[1]),(rewards,values,next_values,done,valid),reverse=True)
    return a,a+values

def run(task,seeds,steps,out):
    train,valid,n=boards_for(task);env=DiagnosticEnv(train,64,num_boxes=n)
    def network(obs):
        x=hk.nets.MLP((512,512))(hk.Flatten()(obs['observation']))
        return hk.Linear(4,w_init=hk.initializers.TruncatedNormal(.01),name='policy')(x),hk.Linear(1,name='value')(x)[...,0]
    net=hk.without_apply_rng(hk.transform(network));optimizer=optax.chain(optax.clip_by_global_norm(.5),optax.adam(3e-4))
    def collect(params,s,ts,key):
        def step(carry,key):
            s,ts=carry;l,v=net.apply(params,ts.observation);a=jax.random.categorical(key,l).astype(jnp.int32)
            ns,nt=env.step(s,a);_,nv=net.apply(params,nt.observation)
            logp=jnp.take_along_axis(jax.nn.log_softmax(l),a[:,None],-1)[:,0]
            terminal=(nt.step_type==2)&(~s.last)
            return (ns,nt),(ts.observation,a,nt.reward,nt.step_type==2,ts.step_type!=2,v,nv,logp,l,
                terminal&jax.vmap(env.corner_deadlock)(ns.board),terminal*jax.vmap(env.boxes)(ns.board))
        (s,ts),batch=jax.lax.scan(step,(s,ts),jax.random.split(key,28))
        obs,a,r,done,mask,v,nv,logp,l,dead,boxes=batch
        advantage,target=gae(r,v,nv,done,mask)
        den=mask.sum();mean=(advantage*mask).sum()/den;std=jnp.sqrt((((advantage-mean)**2)*mask).sum()/den+1e-8)
        advantage=(advantage-mean)/std
        flatten=lambda x:x.reshape((-1,)+x.shape[2:])
        data=jax.tree.map(flatten,(obs,a,mask,logp,l,advantage,target))
        return s,ts,data,dead.sum(),boxes.sum()
    collect=jax.jit(collect)
    def loss(params,data):
        obs,a,mask,oldlogp,oldl,adv,target=data
        l,v=net.apply(params,obs);lp=jnp.take_along_axis(jax.nn.log_softmax(l),a[:,None],-1)[:,0]
        ratio=jnp.exp(lp-oldlogp);den=jnp.maximum(mask.sum(),1)
        avg=lambda x:(x*mask).sum()/den
        pi=-avg(jnp.minimum(ratio*adv,jnp.clip(ratio,.8,1.2)*adv))
        value=.5*avg((v-target)**2);ent=avg(entropy(l))
        return pi+.5*value-.01*ent,dict(pi_loss=pi,value_loss=value,entropy=ent,policy_kl=avg(kl(oldl,l)),
            clip_fraction=avg(jnp.abs(ratio-1)>.2))
    def update(params,optstate,data,key):
        def epoch(carry,key):
            params,optstate=carry
            indices=jax.random.permutation(key,1792).reshape(7,256)
            def minibatch(carry,ids):
                params,optstate=carry;batch=jax.tree.map(lambda x:x[ids],data)
                (value,m),grad=jax.value_and_grad(loss,has_aux=True)(params,batch)
                delta,optstate=optimizer.update(grad,optstate,params);params=optax.apply_updates(params,delta)
                m.update(total_loss=value,global_gradient_norm=optax.global_norm(grad),global_update_norm=optax.global_norm(delta),finite=finite((params,grad)))
                return (params,optstate),m
            return jax.lax.scan(minibatch,(params,optstate),indices)
        (params,optstate),m=jax.lax.scan(epoch,(params,optstate),jax.random.split(key,4))
        return params,optstate,jax.tree.map(jnp.mean,m)
    update=jax.jit(update)
    policy=lambda p,o:net.apply(p,o)[0]
    val=evaluator(valid,n,policy,repeats=128 if task.startswith('fixed') else 1)
    tev=evaluator(train,n,policy,repeats=128 if task.startswith('fixed') else 1)
    for seed in seeds:
        name=f'{task}__ppo__seed{seed}';path=Path(out)/name;path.mkdir(parents=True,exist_ok=True)
        if (path/'result.json').exists():continue
        config=dict(task=task,algorithm='ppo',encoder='mlp',learning_rate=.0003,seed=seed,steps=steps,
            reward='sparse',reset='explicit',actor_streams=64,transitions=28,epochs=4,minibatch=256,
            gamma=.997,gae_lambda=.95,clip=.2,entropy_cost=.01,value_cost=.5,frame_stack=4)
        save(path/'config.json',config);key,pk,ek=jax.random.split(jax.random.PRNGKey(seed),3)
        s,ts=jax.jit(env.reset)(ek);params=jax.jit(net.init)(pk,ts.observation);initial=params;os=optimizer.init(params)
        rows=[];updates=0;metrics=[];previous=np.zeros(4);dead=boxes=0;start=time.monotonic();evalkey=jax.random.PRNGKey(88000+seed)
        for threshold in sorted(set(t for t in [0,10000,25000,50000,steps] if t<=steps)):
            while int(s.steps.sum())<threshold:
                key,ck,uk=jax.random.split(key,3);s,ts,data,dl,bx=collect(params,s,ts,ck)
                dead+=int(dl);boxes+=int(bx);params,os,m=update(params,os,data,uk);m=host(m)
                assert m['finite']==1 and all(np.isfinite(v) for v in m.values());metrics.append(m);updates+=28
            counters=np.array([s.episodes.sum(),s.solves.sum(),s.return_sum.sum(),s.steps.sum()],float);interval=counters-previous;previous=counters
            row=dict(steps=int(counters[3]),updates=updates,seconds=time.monotonic()-start,train=host(tev(params,jax.random.fold_in(evalkey,2))),
                evaluation=host(val(params,evalkey)),greedy=host(val(params,evalkey,True)),episodes=int(interval[0]),successful_episodes=int(interval[1]),
                online_success=float(interval[1]/max(interval[0],1)),external_return=float(interval[2]/max(interval[0],1)),
                deadlock_frequency=dead/max(interval[0],1),terminal_boxes=boxes/max(interval[0],1),
                metrics={k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]} if metrics else {})
            rows.append(row);metrics=[];dead=boxes=0;save(path/'progress.json',dict(config=config,history=rows))
            print(name,threshold,'eval',row['evaluation']['success_rate'],'train',row['train']['success_rate'],flush=True)
        with (path/'policy.pkl').open('wb') as f:pickle.dump(jax.device_get(params),f)
        save(path/'result.json',dict(config=config,history=rows,completed=True,parameter_change_norm=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,params,initial)))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--steps',type=int,default=50000);p.add_argument('--out',default='results/diagnostics')
    a=p.parse_args();run(a.task,a.seeds,a.steps,a.out)
