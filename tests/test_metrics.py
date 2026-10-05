import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ucpred import config as C
from ucpred.metrics import diagnostics, kaggle_auc, level_auc, timing_auc, to_submission_frame


def _kaggle():
    import importlib.util

    spec = importlib.util.spec_from_file_location("km", C.PROJECT_ROOT / "kaggle_metric.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def sample(raw):
    rng = np.random.default_rng(0)
    y = raw.targets[:200]
    pred = np.clip(y + rng.normal(0, 0.8, y.shape), 0, 1).astype(np.float32)
    return raw.train_cases[C.ID_COL].to_numpy()[:200], y, pred


def test_kaggle_auc_equals_official_metric(sample):
    run_nos, y, pred = sample
    expected = _kaggle().score(to_submission_frame(run_nos, y), to_submission_frame(run_nos, pred), C.ID_COL)
    assert kaggle_auc(run_nos, y, pred) == expected
    assert kaggle_auc(run_nos, y, pred) == pytest.approx(roc_auc_score(y.ravel(), pred.ravel()), abs=1e-12)


def test_kaggle_auc_independent_of_row_order(sample):
    run_nos, y, pred = sample
    perm = np.random.default_rng(1).permutation(len(run_nos))
    assert kaggle_auc(run_nos[perm], y[perm], pred[perm]) == pytest.approx(kaggle_auc(run_nos, y, pred))


def test_submission_frame_matches_sample_submission(sample):
    run_nos, y, _ = sample
    sample_cols = pd.read_csv(C.PROJECT_ROOT / "sample_submission.csv", nrows=0).columns.tolist()
    assert to_submission_frame(run_nos, y).columns.tolist() == sample_cols


def test_perfect_and_constant_predictions(sample):
    run_nos, y, _ = sample
    assert kaggle_auc(run_nos, y, y.astype(float)) == 1.0
    oracle_level = np.broadcast_to(y.mean(2, keepdims=True), y.shape)
    assert level_auc(y, y.astype(float)) == pytest.approx(kaggle_auc(run_nos, y, oracle_level))
    assert timing_auc(y, y.astype(float)) == 1.0
    assert timing_auc(y, np.ones_like(y, dtype=float)) == 0.5


def test_timing_auc_matches_sklearn(sample):
    _, y, pred = sample
    pairs = [(n, u) for n in range(20) for u in range(14) if 0 < y[n, u].sum() < 168]
    expected = np.mean([roc_auc_score(y[n, u], pred[n, u]) for n, u in pairs])
    assert timing_auc(y[:20], pred[:20]) == pytest.approx(expected)


def test_diagnostics_keys(sample, raw):
    _, y, pred = sample
    years = raw.train_cases["start"].dt.year.to_numpy()[:200]
    d = diagnostics(y, pred, years)
    assert set(d["per_unit"]) == set(C.UNITS)
    assert set(d["per_year"]) == {"2015"}
