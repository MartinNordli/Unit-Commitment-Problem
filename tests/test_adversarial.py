import numpy as np
import pytest

from ucpred.adversarial import adversarial, ks_statistic


def test_ks_statistic():
    a = np.array([0.0, 1.0, 2.0, 3.0])
    assert ks_statistic(a, a) == 0.0
    assert ks_statistic(a, a + 10.0) == 1.0
    assert ks_statistic(np.array([0.0, 1.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)


def test_adversarial_finds_the_shifted_feature():
    rng = np.random.default_rng(0)
    n = 4000
    is_test = (np.arange(n) >= 3000).astype(float)
    X = rng.normal(size=(n, 3)).astype(np.float32)
    X[is_test == 1, 1] += 2.0
    groups = np.arange(n) // 4
    out = adversarial(X, is_test, groups, ["a", "shifted", "c"], n_threads=2)
    assert out["auc"] > 0.9
    assert next(iter(out["gain_share"])) == "shifted"
    assert next(iter(out["ks"])) == "shifted" and out["ks"]["a"] < 0.1


def test_adversarial_without_shift_is_near_chance():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 3)).astype(np.float32)
    is_test = (np.arange(4000) >= 3000).astype(float)
    out = adversarial(X, is_test, np.arange(4000) // 4, ["a", "b", "c"], n_threads=2)
    assert abs(out["auc"] - 0.5) < 0.05
