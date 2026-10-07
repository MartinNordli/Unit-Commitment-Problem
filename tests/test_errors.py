import numpy as np

from ucpred import config as C
from ucpred.errors import count_timing_grid, hard_schedule, reliability


def _toy(seed=0, n=6):
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.05, 0.95, size=(n, C.N_UNITS, 1))
    y = (rng.uniform(size=(n, C.N_UNITS, C.N_HOURS)) < level).astype(np.float32)
    return rng, y


def test_hard_schedule_switches_on_the_top_hours_of_the_order():
    rng, _ = _toy(1, n=2)
    order = rng.uniform(size=(2, C.N_UNITS, C.N_HOURS))
    count = rng.integers(0, C.N_HOURS + 1, size=(2, C.N_UNITS))
    s = hard_schedule(count, order)
    np.testing.assert_array_equal(s.sum(axis=2), count)
    i, u = 1, 5
    k = count[i, u]
    if 0 < k < C.N_HOURS:
        assert order[i, u][s[i, u] == 1].min() > order[i, u][s[i, u] == 0].max()


def test_count_timing_grid():
    rng, y = _toy(2, n=20)
    p = np.clip(y.mean(axis=2, keepdims=True) + rng.normal(0, 0.3, size=y.shape), 0, 1)
    grid = count_timing_grid(np.arange(20), y, p)
    assert grid["true"]["true"] == 1.0
    assert grid["model"]["model"] < grid["true"]["model"] < 1.0
    assert grid["model"]["model"] < grid["model"]["true"] < 1.0


def test_reliability_of_a_calibrated_prediction():
    rng = np.random.default_rng(3)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    out = reliability(y, p, n_bins=5)
    assert out["bin_lower"] == [0.0, 0.2, 0.4, 0.6, 0.8] and sum(out["n"]) == p.size
    np.testing.assert_allclose(out["observed"], out["mean_pred"], atol=0.01)


def test_worst_cases_skips_cases_with_a_single_label_value():
    import pandas as pd

    from ucpred.errors import worst_cases

    rng, y = _toy(4, n=5)
    y[2] = 0.0
    p = np.clip(y + rng.normal(0, 0.4, size=y.shape), 0, 1).astype(np.float32)
    p[1] = rng.uniform(size=p[1].shape)
    starts = pd.Series(pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC"))
    out = worst_cases(np.arange(5), y, p, starts, np.arange(5.0), {"m": p}, n=3)
    assert out["n_single_class_cases"] == 1
    assert [c["run_no"] for c in out["cases"]][0] == 1 and 2 not in [c["run_no"] for c in out["cases"]]
    assert len(out["cases"][0]["worst_units"]) == 3
