"""Gradient boosted trees on the long (case, unit, hour) format."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .. import config as C
from ..dataset import CaseData
from ..features import CATEGORICAL, to_long


class LGBMModel:
    def __init__(self, model_cfg: dict, n_threads: int):
        self.params = dict(model_cfg.get("params", {}))
        self.num_boost_round = int(model_cfg["num_boost_round"])
        self.n_threads = n_threads
        self.booster: lgb.Booster | None = None

    def fit(self, train: CaseData, seed: int) -> LGBMModel:
        params = {
            "objective": "binary",
            "verbose": -1,
            **self.params,
            "num_threads": self.n_threads,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
        }
        X = to_long(train.features)
        y = train.y.reshape(-1).astype(np.float32)
        names = list(train.features[0].names)
        categorical = [c for c in CATEGORICAL if c in names]
        ds = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=categorical, free_raw_data=True)
        self.booster = lgb.train(params, ds, num_boost_round=self.num_boost_round)
        return self

    def predict(self, data: CaseData) -> np.ndarray:
        p = self.booster.predict(to_long(data.features), num_threads=self.n_threads)
        return p.reshape(len(data), C.N_UNITS, C.N_HOURS).astype(np.float32)
