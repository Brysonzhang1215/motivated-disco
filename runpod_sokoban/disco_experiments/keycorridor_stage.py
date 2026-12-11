"""Explicit curriculum boundary; the released learner is unchanged."""
from disco_experiments.keycorridor_agent import build_from_config
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import numpy as np
from disco_experiments.keycorridor_env import KeyCorridorBatch
from disco_experiments.keycorridor_train import evaluate
from disco_experiments.minatar_train import compact_actor
from disco_experiments.release_train import atomic_pickle
from disco_experiments.runner import save_json

VARIANTS = tuple(f'MiniGrid-KeyCorridorS3R{n}-v0' for n in (1, 2, 3))


def transfer_state(previous, config):
    """Retain full learner/replay/RNG state; reset only the task and its ledger.

    Steps, updates, processed transitions and elapsed time remain cumulative.
    Old replay remains in FIFO and is displaced by naturally collected data.
    No environment state or history is passed off as belonging to the new task.
    """
    before = previous['config']
    mutable = {'env_id', 'physical_steps', 'wall_limit_seconds', 'evaluate_every_steps'}
    if {k:v for k,v in config.items() if k not in mutable} != {k:v for k,v in before.items() if k not in mutable}:
        raise ValueError('Stage transfer cannot change learner, seed or sampling parameters')
    if before['env_id'] not in VARIANTS or config['env_id'] not in VARIANTS:
        raise ValueError('Only the preregistered official S3R1/R2/R3 variants are supported')
    if before['env_id'] == config['env_id']:
        raise ValueError('For the same task use exact continuation')
    if config['physical_steps'] <= previous['env'].steps:
        raise ValueError('Stage target must exceed the cumulative physical step count')
    env = KeyCorridorBatch(config['env_id'], config['actor_streams'], seed=config['seed'],training_seed_count=config.get('training_seed_count',1000000))
    if env.single_observation_spec() != previous['env'].single_observation_spec() or env.single_action_spec() != previous['env'].single_action_spec():
        raise ValueError('Observation/action contract changed')
    if env.max_steps != previous['env'].max_steps:
        raise ValueError('Episode cap changed')
    env.steps = previous['env'].steps
    transferred = previous | dict(config=config, env=env, history=[], controls=None)
    # These objects are deliberately carried intact, including target params,
    # Adam state, update-rule lifetime meta-memory and replay-sampler RNG.
    for name in ('learner', 'actor', 'key', 'replay', 'initial'):
        assert transferred[name] is previous[name]
    return transferred


def prepare(source, config, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    result = json.loads((source/'result.json').read_text())
    if not result['completed']:
        raise ValueError('Source stage must be complete')
    checkpoint = source/'checkpoint.pkl'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != result['checkpoint_sha256']:
        raise ValueError('Source checkpoint hash mismatch')
    with checkpoint.open('rb') as f:
        previous = pickle.load(f)
    transferred = transfer_state(previous, config)
    agent = build_from_config(transferred['env'],config)
    act = compact_actor(agent)
    # "Untrained" always means the original seed's initial agent, never the
    # policy transferred from an easier task.
    transferred['controls'] = {
        'random': evaluate(previous['initial'], agent, act, config, 'random'),
        'untrained': evaluate(jax.device_put(previous['initial']), agent, act, config),
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_pickle(output/'checkpoint.pkl', transferred)
    with (output/'checkpoint.pkl').open('rb') as f:
        restored = pickle.load(f)
    for name in ('learner', 'actor', 'key', 'initial'):
        assert jax.tree.structure(previous[name]) == jax.tree.structure(restored[name])
        for x,y in zip(jax.tree.leaves(previous[name]), jax.tree.leaves(restored[name])):
            np.testing.assert_array_equal(x, y)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    proof = dict(source=str(source), source_checkpoint_sha256=digest,
        transfer_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_task=previous['config']['env_id'], destination_task=config['env_id'],
        cumulative_warmup_steps=previous['env'].steps, cumulative_updates=previous['updates'],
        cumulative_processed_transitions=previous['processed'],
        native_state_bitwise_equal=True,
        retained='Full native learner/optimizer/target/lifetime meta-memory, actor, learning RNG, original initial params and full replay with sampler RNG',
        reset='New task environment and layout RNG (same declared seed); unfinished old episodes discarded; new task-only episode/history ledger',
        replay='Retained FIFO includes old-stage experience until naturally overwritten; no reward filtering or diagnostic data',
        counters='Physical steps, updates, processed transitions and elapsed time are cumulative; training episodes/events and development scores are stage-specific',
        original_initial_control=True)
    save_json(output/'stage_transfer.json', proof)
    print(json.dumps(proof, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.source, json.loads(Path(args.config).read_text()), args.output)


if __name__ == '__main__':
    main()
