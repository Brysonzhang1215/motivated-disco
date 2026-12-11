import json

import jax
import numpy as np
import pytest
from disco_rl.update_rules.disco import DiscoUpdateRule

from disco_experiments.agents import load_disco103
from disco_experiments.baseline_pipeline import RULE_SHA
from disco_experiments.frozen_intrinsic import FrozenRule, IntrinsicModels, verify_frozen_rule
from disco_experiments.intrinsic import Trainable
from disco_experiments.intrinsic_experiment import (
    ONE_BOX_CONFIG, build, distance, dummy_rollout, make_lifetime, make_model, read_checkpoint,
)
from disco_experiments.release_train import atomic_pickle, collect_fn


def test_release_weights_are_passed_through_the_entire_one_box_update():
    """Trace the proposed shapes without running an agent or a discovery update."""
    config = json.loads(ONE_BOX_CONFIG.read_text())
    env, agent = build(config, config["meta_streams"], hybrid=True)
    assert type(agent.update_rule) is DiscoUpdateRule
    model = make_model(agent, config)
    key = jax.ShapeDtypeStruct((2,), np.uint32)
    example = jax.eval_shape(lambda: dummy_rollout(env))
    models = jax.eval_shape(model.initialize, key, example, load_disco103())
    _, state = jax.eval_shape(make_lifetime(env, agent, model.width), key)
    assert isinstance(models.rule, FrozenRule)
    assert [name for name in models._fields if isinstance(getattr(models, name), Trainable)] == [
        "reward", "lifetime"]

    support = collect_fn(env, agent, config["inner_steps"] * config["inner_length"])
    query = collect_fn(env, agent, config["query_length"])
    step = model.meta_step(support, query, config["inner_length"])
    graph = step.trace(models, state, key, True).jaxpr.jaxpr
    leaves = len(jax.tree.leaves(models.rule))
    assert leaves > 0
    # The rule is the first subtree of both the inputs and the outputs. Each output
    # must be the identical graph variable, even if an update would round to zero.
    assert graph.outvars[:leaves] == graph.invars[:leaves]


def test_resume_and_transfer_reject_a_changed_release_weight(tmp_path):
    config = json.loads(ONE_BOX_CONFIG.read_text())
    manifest = dict(config=config, intrinsic_rule=config["intrinsic_rule"], disco103_sha256=RULE_SHA)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    released = jax.device_get(load_disco103())
    placeholder = Trainable({}, ())
    models = IntrinsicModels(FrozenRule(released), placeholder, placeholder)
    path = tmp_path / "discovery.pkl"
    atomic_pickle(path, dict(config=config, models=models))
    assert isinstance(read_checkpoint(path)["models"].rule, FrozenRule)

    leaves, tree = jax.tree.flatten(released)
    leaves[0] = leaves[0].copy()
    leaves[0].view(np.uint8).flat[0] ^= np.uint8(1)
    altered = models._replace(rule=FrozenRule(jax.tree.unflatten(tree, leaves)))
    atomic_pickle(path, dict(config=config, models=altered))
    with pytest.raises(ValueError, match="differs from the release"):
        read_checkpoint(path)


def test_only_intrinsic_networks_update_on_a_runpod_gpu():
    if jax.devices()[0].platform != "gpu":
        pytest.skip("Numerical discovery updates run on Runpod")
    config = json.loads(ONE_BOX_CONFIG.read_text())
    env, agent = build(config, 2, hybrid=True)
    model = make_model(agent, config)
    released = load_disco103()
    key = jax.random.PRNGKey(config["meta_seed"])
    models = model.initialize(key, dummy_rollout(env), released)
    rng, state = make_lifetime(env, agent, model.width)(key)
    support = collect_fn(env, agent, 4 * config["inner_steps"])
    query = collect_fn(env, agent, 8)
    step = model.meta_step(support, query, 4)
    for final in (False, True):
        rng, sample = jax.random.split(rng)
        before = models
        models, state, metrics = step(models, state, sample, final)
        verify_frozen_rule(models, released)
        for name in ("agent_update", "reward_grad", "lifetime_grad"):
            assert np.isfinite(metrics[name]) and metrics[name] > 0
        for net in ("reward", "lifetime"):
            assert float(distance(getattr(models, net).params, getattr(before, net).params)) > 0
