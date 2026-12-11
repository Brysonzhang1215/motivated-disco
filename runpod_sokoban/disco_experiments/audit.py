"""Audit complete data against portable checkpoints and pinned source weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import jax
import numpy as np
from disco_experiments import ROOT
from disco_experiments.agents import weight_sha256
from disco_experiments.state import read_checkpoint
from disco_experiments.runner import save_json


def audit(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    assert weight_sha256() == manifest['hardware']['disco103_sha256']
    subprocess.run(['git','-C',str(ROOT/'vendor/disco_rl'),'diff','--exit-code','--quiet'],check=True)
    records=[]
    for name in manifest['config']['environments']:
        for rule in manifest['config']['algorithms']:
            path=directory/f'{name}__{rule}'
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as f:
                arrays={k:f[k] for k in f.files}
            record=json.loads(path.with_suffix('.json').read_text())
            expected_episodes=200 if name=='empty_rooms' else 50
            expected_limit=100 if name=='empty_rooms' else 10
            assert record['full_lifetimes_complete']
            assert arrays['returns'].shape==(record['lifetimes'],expected_episodes)
            assert np.all((arrays['lengths']>0)&(arrays['lengths']<=expected_limit))
            np.testing.assert_array_equal(arrays['lengths'].sum(axis=1),arrays['physical_steps'])
            choices=arrays['choices']
            if name=='empty_rooms':
                np.testing.assert_array_equal(arrays['returns'],(choices==0).astype(float))
            else:
                reward=np.take_along_axis(arrays['values'],np.maximum(choices,0),axis=1)
                np.testing.assert_array_equal(arrays['returns'],np.where(choices<0,0.,reward))
            if rule!='random':
                payload=read_checkpoint(path.with_suffix('.final.pkl'))
                state=payload['states']
                assert payload['config']==manifest['config']
                assert type(state).__module__=='disco_experiments.state'
                for x in jax.tree.leaves(state):
                    assert np.isfinite(np.asarray(x)).all()
                assert record['parameter_change_l2']>0
                np.testing.assert_array_equal(state.env.returns,arrays['returns'])
                np.testing.assert_array_equal(state.env.lengths,arrays['lengths'])
                assert np.all(state.env.episode==expected_episodes)
                # Plain pickle load must work in a fresh module, not just in
                # the training CLI or through the legacy compatibility reader.
                import pickle
                with path.with_suffix('.final.pkl').open('rb') as f:
                    plain=pickle.load(f)
                np.testing.assert_array_equal(plain['states'].rng,state.rng)
            records.append(dict(run=path.name,complete=True,physical_steps=record['physical_steps'],
                                data_sha256=hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()))
    snapshots=directory/'source_snapshot'
    if snapshots.exists():
        for rel,expected in manifest['hardware']['source_sha256'].items():
            actual=hashlib.sha256((snapshots/Path(rel).name).read_bytes()).hexdigest()
            assert actual==expected
    result=dict(all_checks_passed=True,upstream_unmodified=True,
                frozen_disco103_checksum_unchanged=True,runs=records,
                total_physical_steps=sum(r['physical_steps'] for r in records),
                total_run_wall_seconds=sum(json.loads((directory/(r['run']+'.json')).read_text())['wall_seconds'] for r in records),
                checkpoint_schema='disco_experiments.state.TrainState; legacy names migrated without array changes')
    save_json(directory/'audit.json',result)
    print(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',nargs='?',default='results/science')
    audit(parser.parse_args().directory)

if __name__=='__main__': main()
