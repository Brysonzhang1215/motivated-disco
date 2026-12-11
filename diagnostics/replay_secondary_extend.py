"""Exploratory extension triggered by an independent, paired frozen-policy check.

The initial >=5pp training-curve screen was not met. The user's broader request
was to extend consistently improved configurations: eight fresh was better than
the matched control in each seed on independent 2048-episode evaluation. The
small effect warrants a labelled exploratory extension with the uniform control,
not a retrospective claim that the initial screen passed.
"""
import json
from pathlib import Path
from diagnostics.common import save
from diagnostics.replay_staleness import run_task
root=Path('results/replay_staleness')
records=json.loads((root/'confirmatory_evaluation.json').read_text())
lookup={(r['scope'],r['task'],r['fresh'],r['seed']):r for r in records}
gains=[lookup[('primary','fixed_two',8,s)]['success_rate']-lookup[('primary','fixed_two',0,s)]['success_rate'] for s in [0,1,2]]
assert all(g>0 for g in gains)
save(root/'secondary_extension_decision.json',dict(task='fixed_two',fresh_trajectories=8,paired_gain_by_seed=gains,
    mean_gain=sum(gains)/3,episodes_per_policy_per_seed=2048,initial_five_percentage_point_screen_passed=False,
    exploratory=True,control_included=True,
    rationale='All three seeds improve over matched uniform control on independent frozen evaluation; user requested extending consistently improved configurations. Effect is small and extension is exploratory, not a passed initial screen.',
    extension_steps=200000,unchanged_learning_rate=.0003))
run_task('fixed_two',fresh_counts=[0,8],physical_steps=200000,out=root/'extended',resume_root=root)
