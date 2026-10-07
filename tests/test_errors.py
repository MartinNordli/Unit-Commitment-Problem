import numpy as np
from sklearn.metrics import roc_auc_score

from ucpred import config as C
from ucpred.errors import level_timing_grid, lexicographic_scores, reliability


def _toy(seed=0, n=6):
    rng = np.random.default_rng(seed)
    level = rng.uniform(0.05, 0.95, size=(n, C.N_UNITS, 1))
    y = (rng.uniform(size=(n, C.N_UNITS, C.N_HOURS)) < level).astype(np.float32)
    return rng, y


def _auc(y, s):
    return roc_auc_score(y.ravel(), s.ravel())


def test_lexicographic_scores_rank_pairs_by_level_then_hours_within():
    rng, y = _toy(1)
    p = rng.uniform(size=y.shape)
    level = p.mean(axis=2)
    s = lexicographic_scores(level, p)
    a = np.unravel_index(np.argmax(level), level.shape)
    b = np.unravel_index(np.argmin(level), level.shape)
    assert s[a].min() > s[b].max()
    assert np.array_equal(np.argsort(s[3, 7], kind="stable"), np.argsort(p[3, 7], kind="stable"))


def test_level_timing_grid_orders_the_cells():
    rng, y = _toy(2, n=20)
    noisy_level = np.clip(y.mean(axis=2, keepdims=True) + rng.normal(0, 0.2, size=(20, C.N_UNITS, 1)), 0, 1)
    p = np.clip(noisy_level + rng.normal(0, 0.3, size=y.shape), 0, 1)
    run_nos = np.arange(20)
    grid = level_timing_grid(run_nos, y, p)
    for lv in ("model", "true"):
        assert grid[lv]["none"] < grid[lv]["model"] < grid[lv]["true"]
    for tm in ("none", "model", "true"):
        assert grid["model"][tm] < grid["true"][tm]
    assert grid["true"]["none"] == _auc(y, np.broadcast_to(y.mean(axis=2, keepdims=True), y.shape))
    assert grid["true"]["true"] < 1.0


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
