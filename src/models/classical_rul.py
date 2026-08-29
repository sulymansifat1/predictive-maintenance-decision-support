"""Classical RUL regressors with deterministic seeds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


DEFAULT_SEED = 42


@dataclass
class ClassicalRULModel:
    """Thin wrapper around sklearn regressors."""

    name: str
    model: Any

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalRULModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = self.model.predict(X).astype(float)
        return np.maximum(pred, 0.0)


def make_random_forest(seed: int = DEFAULT_SEED) -> ClassicalRULModel:
    """Conservative RF configuration (documented defaults)."""
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=2,
    )
    return ClassicalRULModel(name="random_forest", model=model)


def make_hist_gradient_boosting(seed: int = DEFAULT_SEED) -> ClassicalRULModel:
    """Conservative HGBR configuration."""
    model = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.08,
        max_iter=200,
        min_samples_leaf=20,
        l2_regularization=0.0,
        random_state=seed,
    )
    return ClassicalRULModel(name="hist_gradient_boosting", model=model)
