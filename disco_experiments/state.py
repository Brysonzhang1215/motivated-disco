"""Stable, importable checkpoint schema, including early CLI checkpoint support."""
import pickle
from typing import NamedTuple


class TrainState(NamedTuple):
    learner: object
    actor: object
    env: object
    ts: object
    rng: object


class _LocalCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Early CLI runs used a class defined in a -m entrypoint. Resolve that
        # historical name to the stable schema without changing any arrays.
        if module == '__main__' and name == 'TrainState':
            return TrainState
        return super().find_class(module, name)


def read_checkpoint(path):
    """Read this project's trusted local pickle, including its initial format."""
    with open(path,'rb') as stream:
        return _LocalCheckpointUnpickler(stream).load()
