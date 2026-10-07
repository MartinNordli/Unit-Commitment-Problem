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


def test_worst_cases_rank_by_error_and_by_auc_on_balanced_weeks():
    import pandas as pd

    from ucpred.errors import worst_cases

    rng, y = _toy(4, n=6)
    y[2] = 0.0
    y[2, 0, :3] = 1.0  # one short block: AUC would be unstable, so it is not ranked by AUC
    p = np.clip(y + rng.normal(0, 0.2, size=y.shape), 0, 1).astype(np.float32)
    p[1] = 1.0 - y[1]  # completely wrong week
    p[2, 0, :3] = 0.0
    starts = pd.Series(pd.date_range("2020-01-01", periods=6, freq="30D", tz="UTC"))
    out = worst_cases(np.arange(6), y, p, starts, np.arange(6.0), {"m": p}, n=3)
    assert out["by_error"][0]["run_no"] == 1 and out["by_error"][0]["mean_abs_error"] == 1.0
    assert out["by_auc"][0]["run_no"] == 1 and out["by_auc"][0]["auc"] == 0.0
    assert 2 not in [c["run_no"] for c in out["by_auc"]] and out["n_cases_ranked_by_auc"] == 5
    assert len(out["by_error"][0]["worst_units"]) == 3


def test_distinct_episodes_keeps_one_week_per_episode():
    import pandas as pd

    from ucpred.errors import distinct_episodes

    starts = pd.Series(pd.to_datetime(["2020-07-01", "2020-07-02", "2020-09-01", "2020-07-20", "2021-01-01"]))
    assert distinct_episodes([0, 1, 3, 2, 4], starts, n=3, gap_days=28) == [0, 2, 4]
    assert distinct_episodes([0, 1, 3, 2, 4], starts, n=2, gap_days=28) == [0, 2]
