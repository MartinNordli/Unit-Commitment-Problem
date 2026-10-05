"""Container passed between the evaluation harness and models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import CaseFeatures


@dataclass
class CaseData:
    run_nos: np.ndarray  # (n,)
    features: list[CaseFeatures]  # one per case
    y: np.ndarray | None  # (n, 14, 168) int8, None for test

    def __len__(self) -> int:
        return len(self.run_nos)

    def subset(self, idx: np.ndarray) -> "CaseData":
        return CaseData(
            run_nos=self.run_nos[idx],
            features=[self.features[i] for i in idx],
            y=None if self.y is None else self.y[idx],
        )
