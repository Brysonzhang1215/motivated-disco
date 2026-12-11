"""Checks for additive continuation bookkeeping and its predeclared gate."""
from types import SimpleNamespace

import numpy as np
import pytest

from diagnostics.sokoban_cadence import CollectionObserver, extension_gate, native_config, NATIVE


def test_gate_requires_improvement_in_every_seed_and_mean_ten_points():
    assert extension_gate([.10,.12,.14])['qualifies_for_500k']
    assert not extension_gate([.25,.25,0.])['qualifies_for_500k']
    assert not extension_gate([.05,.05,.05])['qualifies_for_500k']
    with pytest.raises(ValueError): extension_gate([float('nan')])


def test_non_native_cadence_is_rejected():
    native_config(dict(task='fixed_two',**NATIVE))
    with pytest.raises(AssertionError):
        native_config(dict(task='fixed_two',**(NATIVE|{'collections_per_update':4})))


def test_observer_preserves_outputs_and_excludes_reset_and_bootstrap(tmp_path):
    actions=np.array([[0,1],[2,3],[1,1]],np.int32)
    discounts=np.array([[1,1],[0,1],[1,1]],bool)
    rollout=SimpleNamespace(actions=actions,discounts=discounts)
    result=({},SimpleNamespace(steps=np.array([12,11])),None,rollout,0,0)
    seen=[]
    def native(*args):seen.append(args);return result
    observer=CollectionObserver(native,tmp_path/'actions.json')
    state=SimpleNamespace(steps=np.array([10,10]));key=object()
    assert observer(None,{},state,None,key) is result
    assert seen[0][-1] is key
    np.testing.assert_array_equal(observer.counts,[1,1,0,1])
    observer.flush()
    assert (tmp_path/'actions.json').exists()


def test_observer_rejects_physical_counter_mismatch(tmp_path):
    rollout=SimpleNamespace(actions=np.zeros((2,2),np.int32),discounts=np.ones((2,2),bool))
    observer=CollectionObserver(lambda *args:({},SimpleNamespace(steps=np.array([1,0])),None,rollout,0,0),tmp_path/'a.json')
    with pytest.raises(AssertionError):observer(None,{},SimpleNamespace(steps=np.zeros(2,int)),None,object())
