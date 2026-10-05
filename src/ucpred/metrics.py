"""Metric wrapper and diagnostics (part of the locked evaluation harness).

The headline number always comes from ``kaggle_metric.score``. The
diagnostics decompose it:

* ``level_auc``: micro AUC when every prediction is replaced by the mean
  prediction of its (case, unit) pair. Measures how well the model ranks how
  much each unit runs in each week.
* ``timing_auc``: mean within-(case, unit) AUC over pairs where the unit both
  runs and stops. Measures how well the model picks the hours.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from . import config as C


def _load_kaggle_metric():
    spec = importlib.util.spec_from_file_location("kaggle_metric", C.PROJECT_ROOT / "kaggle_metric.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_KAGGLE = _load_kaggle_metric()


def to_submission_frame(run_nos: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    """(n, 14, 168) array to a frame with ``Run No`` and target columns in submission order."""
    values = np.asarray(values)
    if values.shape[1:] != (C.N_UNITS, C.N_HOURS):
        raise ValueError(f"Expected (n, {C.N_UNITS}, {C.N_HOURS}), got {values.shape}")
    frame = pd.DataFrame(values.reshape(len(values), -1), columns=C.target_columns())
    frame.insert(0, C.ID_COL, np.asarray(run_nos, dtype=int))
    return frame


def kaggle_auc(run_nos: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Micro ROC AUC exactly as computed by the competition (``kaggle_metric.score``)."""
    return _KAGGLE.score(to_submission_frame(run_nos, y_true), to_submission_frame(run_nos, y_pred), C.ID_COL)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = y.ravel()
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p.ravel()))


def level_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    level = np.broadcast_to(y_pred.mean(axis=2, keepdims=True), y_pred.shape)
    return _safe_auc(y_true, level)


def timing_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = y_true.reshape(-1, C.N_HOURS)
    p = y_pred.reshape(-1, C.N_HOURS)
    n_pos = y.sum(1)
    mixed = (n_pos > 0) & (n_pos < C.N_HOURS)
    if not mixed.any():
        return float("nan")
    y, p, n_pos = y[mixed], p[mixed], n_pos[mixed]
    ranks = rankdata(p, axis=1, method="average")
    n_neg = C.N_HOURS - n_pos
    auc = ((ranks * y).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc.mean())


def diagnostics(y_true: np.ndarray, y_pred: np.ndarray, years: np.ndarray) -> dict:
    """Breakdown of a set of predictions (arrays of shape (n, 14, 168))."""
    return {
        "per_unit": {u: _safe_auc(y_true[:, i], y_pred[:, i]) for i, u in enumerate(C.UNITS)},
        "per_year": {str(int(yr)): _safe_auc(y_true[years == yr], y_pred[years == yr]) for yr in np.unique(years)},
        "level_auc": level_auc(y_true, y_pred),
        "timing_auc": timing_auc(y_true, y_pred),
    }
