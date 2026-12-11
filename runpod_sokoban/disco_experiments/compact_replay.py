"""Lossless binary-observation replay for the released feedforward Disco agent.

Only behaviour logits are consumed from saved agent outputs by the Disco103
input specification and Retrace. Current and target y/z/q/aux predictions are
still evaluated by the original learner. This removes unused historical copies,
not any network head. Binary symbolic frames are bit-packed without quantizing
logits or rewards. Unsupported actor state/observation formats fail explicitly.
"""
import jax
import numpy as np
from disco_rl import types


class CompactReplay:
    def __init__(self,capacity,seed):
        self.capacity=capacity
        self.rng=np.random.default_rng(seed)
        self.data=None
        self.observation_shape=None
        self.cursor=self.size=0

    def add(self,rollout):
        if jax.tree.leaves(rollout.states):
            raise ValueError('Compact replay requires a stateless agent torso')
        if set(rollout.observations)!={'observation'}:
            raise ValueError('Compact replay requires the binary Sokoban observation')
        observation,actions,rewards,discounts,logits=jax.device_get((
            rollout.observations['observation'],rollout.actions,rollout.rewards,
            rollout.discounts,rollout.agent_outs['logits']))
        observation=np.asarray(observation)
        if observation.dtype!=np.float32 or not np.all((observation==0)|(observation==1)):
            raise ValueError('Observation packing must be lossless: float32 zeros and ones only')
        if np.asarray(actions).dtype!=np.int32 or np.asarray(rewards).dtype!=np.float32 or np.asarray(logits).dtype!=np.float32:
            raise ValueError('Replay expects int32 actions and float32 rewards/logits; implicit quantization is forbidden')
        if not np.array_equal(np.asarray(rollout.logits),np.asarray(logits)):
            raise ValueError('Actor logits differ from behaviour logits')
        shape=observation.shape[2:]
        if self.observation_shape is None: self.observation_shape=shape
        if shape!=self.observation_shape: raise ValueError('Observation shape changed')
        t,b=observation.shape[:2]
        packed=np.packbits(observation.reshape(t,b,-1).astype(np.uint8),axis=-1)
        if not np.all((actions>=0)&(actions<256)): raise ValueError('Action cannot be stored as uint8')
        if not np.all((discounts==0)|(discounts==1)): raise ValueError('Discount mask is not binary')
        items=dict(observation=packed,actions=np.asarray(actions,np.uint8),
            rewards=np.asarray(rewards,np.float32),discounts=np.asarray(discounts,bool),
            logits=np.asarray(logits,np.float32))
        items={k:np.swapaxes(v,0,1) for k,v in items.items()}
        if self.data is None:
            self.data={k:np.empty((self.capacity,)+v.shape[1:],v.dtype) for k,v in items.items()}
        if b>self.capacity: raise ValueError('Actor batch exceeds replay capacity')
        indices=(self.cursor+np.arange(b))%self.capacity
        for k,v in items.items(): self.data[k][indices]=v
        self.cursor=int((self.cursor+b)%self.capacity)
        self.size=min(self.capacity,self.size+b)

    def sample(self,batch):
        indices=self.rng.integers(self.size,size=batch)
        values={k:np.swapaxes(v[indices],0,1) for k,v in self.data.items()}
        bits=np.unpackbits(values.pop('observation'),axis=-1,count=int(np.prod(self.observation_shape)))
        observations=bits.reshape(bits.shape[:2]+self.observation_shape).astype(np.float32)
        logits=values.pop('logits')
        return types.ActorRollout(observations={'observation':observations},
            actions=values['actions'].astype(np.int32),rewards=values['rewards'],
            discounts=values['discounts'],agent_outs={'logits':logits},states={},logits=logits)

    @property
    def allocated_bytes(self):
        return 0 if self.data is None else sum(v.nbytes for v in self.data.values())

    @property
    def occupied_bytes(self):
        return self.allocated_bytes*self.size//self.capacity

    def __getstate__(self):
        state=self.__dict__.copy()
        # Never serialize unwritten np.empty rows. Preserve the arena capacity
        # and exact sampler/cursor while checkpointing only occupied storage.
        if self.data is not None and self.size<self.capacity:
            state['data']={k:v[:self.size] for k,v in self.data.items()}
        return state

    def __setstate__(self,state):
        self.__dict__.update(state)
        if self.data is not None and self.size<self.capacity:
            occupied=self.data
            self.data={k:np.empty((self.capacity,)+v.shape[1:],v.dtype) for k,v in occupied.items()}
            for k,v in occupied.items(): self.data[k][:self.size]=v
