from types import SimpleNamespace

import numpy as np
import pytest

from ucpred import config as C
from ucpred.ensemble import blend, fit_weights, logit, nested, simplex_grid


def test_simplex_grid():
    g = simplex_grid(3, 0.25)
    assert len(g) == 15 and np.allclose(g.sum(axis=1), 1.0) and (g >= 0).all()
    assert np.allclose(simplex_grid(1, 0.5), [[1.0]])
    with pytest.raises(ValueError):
        simplex_grid(2, 0.3)


def test_blend_with_one_hot_weights_returns_the_member():
    p = np.random.default_rng(0).uniform(0.01, 0.99, size=(2, 5, 3))
    np.testing.assert_allclose(blend(logit(p), np.array([0.0, 1.0])), p[1], rtol=1e-9)


def _members(n=24, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, C.N_UNITS, C.N_HOURS)) < 0.4).astype(np.float32)
    good = np.clip(0.5 * y + 0.25 + 0.2 * rng.normal(size=y.shape), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, size=y.shape)
    return y, logit(np.stack([good, noise]))


def test_fit_weights_prefers_the_informative_member():
    y, z = _members()
    w = fit_weights(z, y, simplex_grid(2, 0.1))
    assert w[0] >= 0.8


def test_nested_scores_each_fold_with_weights_fitted_elsewhere():
    y, z = _members()
    run_nos = np.arange(100, 124)
    folds = [SimpleNamespace(name=str(k), val_run_nos=run_nos[k::3]) for k in range(3)]
    res = nested(z, y, run_nos, folds, simplex_grid(2, 0.1))
    assert not np.isnan(res["pred"]).any()
    assert set(res["per_fold"]) == {"0", "1", "2"}
    for fold in res["per_fold"].values():
        assert fold["weights"][0] >= 0.8 and fold["auc"] > 0.8
