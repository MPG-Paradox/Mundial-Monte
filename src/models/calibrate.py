"""Multiclass probability calibration.

The tournament simulation multiplies thousands of match probabilities together,
so miscalibration compounds badly. We calibrate the blended W/D/L probabilities
with per-class isotonic (or sigmoid) regression fitted on a time-based holdout,
then renormalize so each row sums to 1.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

# Class order used everywhere: 0 = away win, 1 = draw, 2 = home win.
CLASSES = (0, 1, 2)


class MulticlassCalibrator:
    def __init__(self, method: str = "isotonic"):
        self.method = method
        self.models: dict[int, object] = {}

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "MulticlassCalibrator":
        """probs: (n, 3) predicted probabilities; y: (n,) true class in {0,1,2}."""
        probs = np.asarray(probs, dtype=float)
        y = np.asarray(y)
        for k, cls in enumerate(CLASSES):
            target = (y == cls).astype(float)
            if self.method == "isotonic":
                m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                m.fit(probs[:, k], target)
            else:  # sigmoid / Platt
                m = LogisticRegression()
                m.fit(probs[:, k].reshape(-1, 1), target)
            self.models[cls] = m
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        out = np.zeros_like(probs)
        for k, cls in enumerate(CLASSES):
            m = self.models[cls]
            if self.method == "isotonic":
                out[:, k] = m.predict(probs[:, k])
            else:
                out[:, k] = m.predict_proba(probs[:, k].reshape(-1, 1))[:, 1]
        # Renormalize rows; guard against all-zero rows.
        row = out.sum(axis=1, keepdims=True)
        row[row == 0] = 1.0
        return out / row
