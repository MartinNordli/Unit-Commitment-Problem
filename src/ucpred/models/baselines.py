"""Simple predictors for the report: logistic regression and a random forest.

Both use the long (case, unit, hour) format with the same features as the
GBDT. Categorical unit and plant ids are one-hot encoded for the logistic
regression; the forest uses them as ordinal codes.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .. import config as C
from ..dataset import CaseData
from ..features import CATEGORICAL, to_long


class _LongFormatModel:
    def __init__(self, model_cfg: dict, n_threads: int):
        self.params = dict(model_cfg.get("params", {}))
        self.row_fraction = float(model_cfg.get("row_fraction", 1.0))
        self.n_threads = n_threads
        self.model = None

    def _build(self, names: list[str], seed: int):
        raise NotImplementedError

    def fit(self, train: CaseData, seed: int):
        X = to_long(train.features)
        y = train.y.reshape(-1)
        if self.row_fraction < 1.0:
            keep = np.random.default_rng(seed).random(len(y)) < self.row_fraction
            X, y = X[keep], y[keep]
        self.model = self._build(list(train.features[0].names), seed).fit(X, y)
        return self

    def predict(self, data: CaseData) -> np.ndarray:
        p = self.model.predict_proba(to_long(data.features))[:, 1]
        return p.reshape(len(data), C.N_UNITS, C.N_HOURS).astype(np.float32)


class LogRegModel(_LongFormatModel):
    def _build(self, names, seed):
        cat = [i for i, n in enumerate(names) if n in CATEGORICAL]
        num = [i for i, n in enumerate(names) if n not in CATEGORICAL]
        prep = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)]
        )
        clf = LogisticRegression(max_iter=int(self.params.get("max_iter", 300)), C=float(self.params.get("C", 1.0)))
        return Pipeline([("prep", prep), ("clf", clf)])


class RandomForestModel(_LongFormatModel):
    def _build(self, names, seed):
        return RandomForestClassifier(**self.params, n_jobs=self.n_threads, random_state=seed)
