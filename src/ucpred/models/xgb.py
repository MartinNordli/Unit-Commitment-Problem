"""XGBoost on the long (case, unit, hour) format: a second GBDT family for the ensemble."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from .. import config as C
from ..dataset import CaseData
from ..features import CATEGORICAL, to_long


class XGBModel:
    def __init__(self, model_cfg: dict, n_threads: int):
        self.params = dict(model_cfg.get("params", {}))
        self.num_boost_round = int(model_cfg["num_boost_round"])
        self.n_threads = n_threads
        self.booster: xgb.Booster | None = None

    def _matrix(self, data: CaseData, label: np.ndarray | None = None) -> xgb.DMatrix:
        names = list(data.features[0].names)
        types = ["c" if n in CATEGORICAL else "q" for n in names]
        return xgb.DMatrix(
            to_long(data.features), label=label, feature_names=names, feature_types=types,
            enable_categorical=True, nthread=self.n_threads,
        )

    def fit(self, train: CaseData, seed: int) -> "XGBModel":
        params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "verbosity": 0,
            **self.params,
            "nthread": self.n_threads,
            "seed": seed,
        }
        dtrain = self._matrix(train, train.y.reshape(-1).astype(np.float32))
        self.booster = xgb.train(params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict(self, data: CaseData) -> np.ndarray:
        p = self.booster.predict(self._matrix(data))
        return p.reshape(len(data), C.N_UNITS, C.N_HOURS).astype(np.float32)
