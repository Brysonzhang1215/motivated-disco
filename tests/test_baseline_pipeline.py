from disco_experiments.baseline_pipeline import passes


def result(solve=.1,returns=-9,completed=True):
    return dict(completed=completed,history=[dict(validation=dict(sampled=dict(solve_rate=solve,mean_return=returns)))],
        baseline=dict(random=dict(solve_rate=0,mean_return=-11.6),untrained=dict(solve_rate=0,mean_return=-11.5)))


def test_working_gate_rejects_incomplete_lucky_or_worse_than_controls():
    assert passes(result())
    assert not passes(result(completed=False))
    assert not passes(result(solve=.01))
    assert not passes(result(returns=-11.7))
    assert not passes(result(solve=float('nan')))
    assert not passes(result(returns=float('nan')))
    assert not passes(result(solve=0),minimum_solve=0)
    assert passes(result(solve=.02),minimum_solve=0)
