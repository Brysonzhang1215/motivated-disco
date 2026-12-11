"""Native RGB environments hosted in independent CPU processes."""
import multiprocessing as mp

import cloudpickle
import crafter
import numpy as np


class World:
    def __init__(self, seed):
        self.seed = int(seed)
        self.env = crafter.Env(seed=self.seed, size=(64, 64), length=10_000, reward=True)
        self.episodes = []
        self.moves = 0
        self.reset()

    def reset(self):
        pixels = self.env.reset()
        assert pixels.dtype == np.uint8 and pixels.shape == (64, 64, 3)
        self.frame = np.concatenate([pixels] * 4, axis=-1)
        self.last = False
        self.reward = self.episode_return = 0.
        self.length = 0

    def advance(self, action):
        if self.last:
            self.reset()
            return
        pixels, self.reward, self.last, info = self.env.step(int(action))
        self.frame = np.concatenate([self.frame[..., 3:], pixels], axis=-1)
        self.length += 1
        self.moves += 1
        self.episode_return += float(self.reward)
        if self.last:
            self.episodes.append(dict(seed=self.seed, episode=len(self.episodes),
                                      moves=self.length, native_return=self.episode_return,
                                      native_discount=float(info['discount']),
                                      achievements=dict(info['achievements'])))


def _serve(pipe):
    world = None
    try:
        while True:
            op, arg = pipe.recv()
            if op == 'close':
                break
            if op == 'init':
                world = World(arg)
            elif op == 'restore':
                world = cloudpickle.loads(arg)
            elif op == 'snapshot':
                pipe.send(cloudpickle.dumps(world))
                continue
            elif op == 'step':
                world.advance(arg)
            else:
                raise ValueError(op)
            pipe.send((world.frame, world.moves, world.last, world.reward,
                       world.episodes[-1] if world.last else None))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


class ActorWorld:
    def __init__(self):
        ctx = mp.get_context('spawn')
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=_serve, args=(child,), daemon=True)
        self.worker.start()
        child.close()

    def initialize(self, seed, saved=None):
        self.episodes = []
        self.pipe.send(('init', seed) if saved is None else ('restore', saved))
        self.receive()

    def send_action(self, action):
        self.pipe.send(('step', int(action)))

    def receive(self):
        self.frame, self.moves, self.last, self.reward, episode = self.pipe.recv()
        if episode is not None:
            self.episodes.append(episode)

    def snapshot(self):
        self.pipe.send(('snapshot', None))
        return self.pipe.recv()

    def close(self):
        self.pipe.send(('close', None))
        self.pipe.close()
        self.worker.join(10)
