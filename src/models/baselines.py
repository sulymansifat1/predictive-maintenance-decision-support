"""Simple RUL baselines for LOBO evaluation (no held-out trajectory length)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression


@dataclass
class MeanRULBaseline:
    """Predict the mean training RUL for every test sample.

    Does not use held-out bearing length or any test features.
    """

    mean_rul_: float = 0.0

    def fit(self, y_train: np.ndarray) -> "MeanRULBaseline":
        y = np.asarray(y_train, dtype=float).reshape(-1)
        if y.size == 0:
            raise ValueError("empty training RUL")
        self.mean_rul_ = float(np.mean(y))
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        if n_samples < 0:
            raise ValueError("n_samples must be >= 0")
        return np.full(n_samples, self.mean_rul_, dtype=float)


@dataclass
class LinearElapsedBaseline:
    """Linear regression: RUL ~ elapsed_seconds on training rows only.

    A weak time-based baseline. Does not use held-out final length.
    Predictions are clipped at 0 (RUL cannot be negative).
    """

    model: LinearRegression | None = None

    def fit(self, elapsed_train: np.ndarray, y_train: np.ndarray) -> "LinearElapsedBaseline":
        x = np.asarray(elapsed_train, dtype=float).reshape(-1, 1)
        y = np.asarray(y_train, dtype=float).reshape(-1)
        self.model = LinearRegression()
        self.model.fit(x, y)
        return self

    def predict(self, elapsed: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("baseline not fitted")
        x = np.asarray(elapsed, dtype=float).reshape(-1, 1)
        pred = self.model.predict(x).astype(float)
        return np.maximum(pred, 0.0)
