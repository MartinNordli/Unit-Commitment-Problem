import numpy as np
import pytest

from ucpred import config as C
from ucpred.dataset import CaseData
from ucpred.features import StaticContext, build_features
from ucpred.models import build_model


@pytest.fixture(scope="module")
def small(raw, builder):
    static = StaticContext.from_raw(raw)
    cases = raw.train_cases.iloc[:40]
    feats = [build_features(w, static) for w in builder.build_all(cases)]
    return CaseData(cases[C.ID_COL].to_numpy(), feats, raw.targets[:40])


@pytest.mark.parametrize(
    "cfg",
    [
        {"type": "logreg", "params": {"max_iter": 2000}},
        {"type": "rf", "row_fraction": 0.2, "params": {"n_estimators": 5, "max_depth": 6}},
    ],
)
def test_baseline_fit_predict(small, cfg):
    model = build_model(cfg, 2).fit(small.subset(np.arange(30)), seed=0)
    pred = model.predict(small.subset(np.arange(30, 40)))
    assert pred.shape == (10, C.N_UNITS, C.N_HOURS)
    assert np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all()
