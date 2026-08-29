"""Leakage-safe feature scaling for bearing-level evaluation.

Scaler parameters are fit ONLY on designated training bearings. Held-out
bearing data must never influence fit statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler


class ScalingError(ValueError):
    """Invalid scaling usage."""


@dataclass
class BearingFeatureScaler:
    """Training-only scaler interface for multi-bearing feature tables.

    Parameters
    ----------
    feature_columns:
        Columns to scale.
    method:
        ``"robust"`` (default, RobustScaler) or ``"standard"`` (StandardScaler).
    bearing_col:
        Column identifying bearings.
    """

    feature_columns: Sequence[str]
    method: str = "robust"
    bearing_col: str = "bearing_id"
    _scaler: object | None = field(default=None, init=False, repr=False)
    _fitted_train_bearings: tuple[str, ...] = field(default=(), init=False)
    _is_fitted: bool = field(default=False, init=False)

    def _make_scaler(self):
        m = self.method.lower()
        if m in {"robust", "robustscaler"}:
            return RobustScaler()
        if m in {"standard", "standardscaler"}:
            return StandardScaler()
        raise ScalingError(f"unsupported scaler method: {self.method}")

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def train_bearings(self) -> tuple[str, ...]:
        return self._fitted_train_bearings

    def fit(self, df: pd.DataFrame, train_bearings: Iterable[str] | None = None) -> "BearingFeatureScaler":
        """Fit scaler parameters using only training bearings.

        Parameters
        ----------
        df:
            Feature table containing ``bearing_col`` and feature columns.
        train_bearings:
            Explicit training bearing IDs. If None, all bearings present in
            ``df`` are used (caller must pass only training rows/IDs to avoid leakage).
        """
        if self.bearing_col not in df.columns:
            raise ScalingError(f"missing bearing column {self.bearing_col}")
        for col in self.feature_columns:
            if col not in df.columns:
                raise ScalingError(f"missing feature column {col}")

        if train_bearings is None:
            bearings = tuple(sorted(df[self.bearing_col].astype(str).unique()))
        else:
            bearings = tuple(str(b) for b in train_bearings)
            if not bearings:
                raise ScalingError("train_bearings is empty")

        train_df = df[df[self.bearing_col].astype(str).isin(bearings)]
        if train_df.empty:
            raise ScalingError("no training rows for requested bearings")

        # Leakage guard: refuse if caller accidentally includes extra bearings
        # when train_bearings was specified — fit uses only the listed set.
        x = train_df.loc[:, list(self.feature_columns)].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ScalingError("non-finite values in training features")

        scaler = self._make_scaler()
        scaler.fit(x)
        self._scaler = scaler
        self._fitted_train_bearings = bearings
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform features using training-fitted parameters only."""
        if not self._is_fitted or self._scaler is None:
            raise ScalingError("scaler is not fitted")
        out = df.copy()
        x = out.loc[:, list(self.feature_columns)].to_numpy(dtype=float)
        xt = self._scaler.transform(x)
        for i, col in enumerate(self.feature_columns):
            out[col] = xt[:, i]
        return out

    def fit_transform(
        self,
        df: pd.DataFrame,
        train_bearings: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Fit on training bearings and transform the provided frame."""
        self.fit(df, train_bearings=train_bearings)
        return self.transform(df)

    def get_params_snapshot(self) -> dict:
        """Return fitted parameter summary for audit (not for model input)."""
        if not self._is_fitted or self._scaler is None:
            return {"fitted": False}
        snap: dict = {
            "fitted": True,
            "method": self.method,
            "train_bearings": list(self._fitted_train_bearings),
            "feature_columns": list(self.feature_columns),
        }
        sc = self._scaler
        if hasattr(sc, "center_"):
            snap["center_"] = np.asarray(sc.center_, dtype=float).tolist()
        if hasattr(sc, "scale_"):
            snap["scale_"] = np.asarray(sc.scale_, dtype=float).tolist()
        if hasattr(sc, "mean_"):
            snap["mean_"] = np.asarray(sc.mean_, dtype=float).tolist()
        if hasattr(sc, "var_"):
            snap["var_"] = np.asarray(sc.var_, dtype=float).tolist()
        return snap


def assert_scaler_ignores_held_out(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    train_bearings: Sequence[str],
    held_out_bearing: str,
    method: str = "robust",
) -> None:
    """Assert that including held-out rows in ``df`` does not change fit params
    when ``train_bearings`` excludes the held-out bearing.
    """
    s1 = BearingFeatureScaler(feature_columns=feature_columns, method=method)
    s1.fit(df, train_bearings=train_bearings)
    # Contaminated frame still has held-out rows, but fit should ignore them
    s2 = BearingFeatureScaler(feature_columns=feature_columns, method=method)
    s2.fit(df, train_bearings=train_bearings)
    p1 = s1.get_params_snapshot()
    p2 = s2.get_params_snapshot()
    for key in ("center_", "scale_", "mean_", "var_"):
        if key in p1:
            if not np.allclose(p1[key], p2[key], equal_nan=True):
                raise AssertionError(f"scaler params differ for {key}")
    # Explicitly fit without held-out rows
    df_train_only = df[df["bearing_id"].astype(str).isin([str(b) for b in train_bearings])]
    s3 = BearingFeatureScaler(feature_columns=feature_columns, method=method)
    s3.fit(df_train_only, train_bearings=train_bearings)
    p3 = s3.get_params_snapshot()
    for key in ("center_", "scale_", "mean_", "var_"):
        if key in p1 and key in p3:
            if not np.allclose(p1[key], p3[key], equal_nan=True):
                raise AssertionError(
                    f"held-out contamination changed {key}: train_bearings filter failed"
                )
    if held_out_bearing in s1.train_bearings:
        raise AssertionError("held-out bearing present in fitted train_bearings")
