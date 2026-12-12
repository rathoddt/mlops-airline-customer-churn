from churn.cleaning import clean
from churn.config import load_params
from churn.monitor import drift_report
from churn.synthetic import make_raw
from churn.tracking import should_promote


def test_no_champion_promotes():
    assert should_promote(0.5, None)


def test_gate_requires_improvement():
    assert should_promote(0.92, 0.91)
    assert not should_promote(0.91, 0.91)
    assert not should_promote(0.905, 0.91)
    assert not should_promote(0.912, 0.91, min_delta=0.005)


def test_same_distribution_no_drift_shifted_drift():
    cfg = load_params()["monitor"]
    ref = clean(make_raw(3000, seed=1))
    same = clean(make_raw(3000, seed=2))
    assert not drift_report(ref, same, {**cfg, "p_value": 0.001})["drift_detected"]

    shifted = same.copy()
    shifted["Age"] = shifted["Age"] + 25
    shifted["Departure Delay in Minutes"] = shifted["Departure Delay in Minutes"] + 60
    rep = drift_report(ref, shifted, cfg)
    assert rep["drift_detected"] and rep["features"]["Age"]["drifted"]
