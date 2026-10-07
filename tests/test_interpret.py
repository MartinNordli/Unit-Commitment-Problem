import lightgbm as lgb
import numpy as np
import pytest

from ucpred import config as C
from ucpred.features import FEATURE_SETS, StaticContext
from ucpred.interpret import (
    GROUPS,
    NOT_PERMUTED,
    cumulative_raw_scores,
    dependence,
    feature_groups,
    group_of,
    permute_group,
)


def test_every_feature_of_every_feature_set_has_one_group(raw, builder):
    static = StaticContext.from_raw(raw)
    window = builder.build_all(raw.train_cases.iloc[:1])[0]
    for build in FEATURE_SETS.values():
        names = list(build(window, static).names)
        groups = feature_groups(names)
        assert sorted(j for cols in groups.values() for j in cols) == list(range(len(names)))
    assert group_of("hyd_catch_fill") == "hydraulic" and group_of("be_global_margin") == "breakeven"
    with pytest.raises(ValueError):
        group_of("unknown")


def test_unit_group_is_constant_across_cases_so_it_is_not_permuted(raw, builder):
    static = StaticContext.from_raw(raw)
    windows = builder.build_all(raw.train_cases.iloc[:3])
    feats = [FEATURE_SETS["hydraulic_be_global"](w, static) for w in windows]
    cols = [feats[0].unit_names.index(n) for n in GROUPS["unit"]]
    unit = [f.unit[:, cols] for f in feats]
    assert NOT_PERMUTED == ("unit",)
    assert all(np.array_equal(unit[0], u) for u in unit[1:])


def test_permute_group_moves_only_the_group_between_cases():
    n_cases, rows, n_feat = 3, C.N_UNITS * C.N_HOURS, 4
    X = np.arange(n_cases * rows * n_feat, dtype=np.float32).reshape(n_cases * rows, n_feat)
    perm = np.array([2, 0, 1])
    out = permute_group(X, n_cases, [1, 3], perm).reshape(n_cases, rows, n_feat)
    cases = X.reshape(n_cases, rows, n_feat)
    assert np.array_equal(out[:, :, [0, 2]], cases[:, :, [0, 2]])
    assert np.array_equal(out[:, :, [1, 3]], cases[perm][:, :, [1, 3]])
    assert np.array_equal(X.reshape(n_cases, rows, n_feat), cases)  # input untouched


def test_cumulative_raw_scores_end_at_the_full_prediction():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = (X[:, 0] + rng.normal(size=500) > 0).astype(float)
    params = {"objective": "binary", "verbose": -1, "num_threads": 1, "seed": 0}
    booster = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=30)
    iters, scores = cumulative_raw_scores(booster, X, step=8, n_threads=1)
    assert iters == [8, 16, 24, 30]
    np.testing.assert_allclose(scores[-1], booster.predict(X, raw_score=True), atol=1e-9)
    np.testing.assert_allclose(scores[0], booster.predict(X, raw_score=True, num_iteration=8), atol=1e-9)


def test_dependence_bins_follow_a_monotone_effect():
    x = np.linspace(0, 1, 1000)
    out = dependence(x, 2 * x, n_bins=10)
    assert len(out["x"]) == 10 and sum(out["n"]) == 1000
    assert np.all(np.diff(out["shap_mean"]) > 0)
    discrete = dependence(np.repeat([0.0, 1.0], 50), np.repeat([-1.0, 1.0], 50))
    assert discrete["shap_mean"][0] == -1.0 and discrete["shap_mean"][-1] == 1.0
