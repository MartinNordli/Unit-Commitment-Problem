"""Model registry. Every model implements ``fit(train: CaseData, seed: int)`` and
``predict(data: CaseData) -> np.ndarray`` of shape (n, 14, 168) with probabilities."""

from __future__ import annotations


def build_model(model_cfg: dict, n_threads: int):
    kind = model_cfg["type"]
    if kind == "lgbm":
        from .gbdt import LGBMModel

        return LGBMModel(model_cfg, n_threads)
    if kind == "logreg":
        from .baselines import LogRegModel

        return LogRegModel(model_cfg, n_threads)
    if kind == "rf":
        from .baselines import RandomForestModel

        return RandomForestModel(model_cfg, n_threads)
    if kind == "xgb":
        from .xgb import XGBModel

        return XGBModel(model_cfg, n_threads)
    if kind == "ucnet":
        from .ucnet import UCNetModel

        return UCNetModel(model_cfg, n_threads)
    if kind == "stnet":
        from .stnet import STNetModel

        return STNetModel(model_cfg, n_threads)
    raise ValueError(f"Unknown model type {kind!r}")
