"""Interpretable health-indicator candidates (no RUL as input).

Orientation convention
----------------------
Approximately:
  HI ≈ 1.0 → healthy / early life
  HI ≈ 0.0 → severe degradation / near failure

Selected STEP-4 features generally **increase** with degradation. They are
oriented so that higher HI means healthier condition.

No isotonic regression against RUL. No supervised model. No forced monotonicity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.rul.scaling import BearingFeatureScaler, ScalingError

EPS = 1e-12

# Features that increase with degradation (STEP 4 evidence) — invert for HI.
DEFAULT_INCREASING_FEATURES: tuple[str, ...] = (
    "horizontal_kurtosis",
    "horizontal_peak",
    "horizontal_peak_to_peak",
    "vertical_kurtosis",
    "vertical_peak_to_peak",
    "horizontal_rms",
)


@dataclass
class HIFitState:
    """Training-only state for transforming HIs on any bearing."""

    feature_columns: tuple[str, ...]
    increasing_features: tuple[str, ...]
    train_bearings: tuple[str, ...]
    # HI-A / HI-C robust scaler params via sklearn object snapshot path
    scaler_method: str
    scaler: BearingFeatureScaler
    # HI-A equal weights baseline
    hi_a_q_low: float
    hi_a_q_high: float
    # HI-B empirical reference samples per feature (training only)
    hi_b_references: dict[str, np.ndarray]
    # HI-C weights and affine map
    hi_c_weights: np.ndarray
    hi_c_q_low: float
    hi_c_q_high: float


def _orient_scaled_matrix(
    x_scaled: np.ndarray,
    feature_columns: Sequence[str],
    increasing_features: Sequence[str],
) -> np.ndarray:
    """Orient scaled features so larger value ⇒ healthier."""
    out = np.array(x_scaled, dtype=float, copy=True)
    inc = set(increasing_features)
    for j, col in enumerate(feature_columns):
        if col in inc:
            out[:, j] = -out[:, j]
    return out


def _affine_01(values: np.ndarray, q_low: float, q_high: float) -> np.ndarray:
    """Map values to ~[0, 1] using training quantiles (high → healthy ≈ 1)."""
    denom = q_high - q_low
    if abs(denom) <= EPS:
        return np.full_like(values, 0.5, dtype=float)
    y = (values - q_low) / denom
    return np.clip(y, 0.0, 1.0)


def _empirical_percentile(x: float, ref: np.ndarray) -> float:
    """Fraction of training reference samples <= x (ECDF)."""
    if ref.size == 0:
        return float("nan")
    return float(np.mean(ref <= x))


def fit_health_indicators(
    df: pd.DataFrame,
    train_bearings: Sequence[str],
    feature_columns: Sequence[str],
    increasing_features: Sequence[str] | None = None,
    scaler_method: str = "robust",
    bearing_col: str = "bearing_id",
    index_col: str = "measurement_index",
) -> HIFitState:
    """Fit HI construction parameters on training bearings only."""
    if increasing_features is None:
        increasing_features = tuple(
            f for f in DEFAULT_INCREASING_FEATURES if f in feature_columns
        )
    train_bearings = tuple(str(b) for b in train_bearings)
    train_df = df[df[bearing_col].astype(str).isin(train_bearings)].copy()
    if train_df.empty:
        raise ValueError("no training data for HI fit")

    scaler = BearingFeatureScaler(
        feature_columns=list(feature_columns),
        method=scaler_method,
        bearing_col=bearing_col,
    )
    scaler.fit(train_df, train_bearings=train_bearings)
    train_scaled = scaler.transform(train_df)
    x = train_scaled.loc[:, list(feature_columns)].to_numpy(dtype=float)
    x_or = _orient_scaled_matrix(x, feature_columns, increasing_features)

    # --- HI-A: equal-weight baseline aggregation ---
    hi_a_raw = x_or.mean(axis=1)
    hi_a_q_low = float(np.quantile(hi_a_raw, 0.05))
    hi_a_q_high = float(np.quantile(hi_a_raw, 0.95))

    # --- HI-B: training empirical references (raw features, not scaled) ---
    refs: dict[str, np.ndarray] = {}
    raw = train_df.loc[:, list(feature_columns)]
    for col in feature_columns:
        refs[col] = raw[col].to_numpy(dtype=float)

    # --- HI-C: weights from training-only |Spearman(feature, time)| ---
    weights = []
    for col in feature_columns:
        w_list = []
        for b in train_bearings:
            g = train_df[train_df[bearing_col].astype(str) == b].sort_values(index_col)
            if len(g) < 3:
                continue
            t = g[index_col].to_numpy(dtype=float)
            y = g[col].to_numpy(dtype=float)
            mask = np.isfinite(t) & np.isfinite(y)
            if mask.sum() < 3:
                continue
            rho, _ = spearmanr(t[mask], y[mask])
            if rho is not None and np.isfinite(rho):
                # Increasing degradation features: positive rho expected; use abs
                w_list.append(abs(float(rho)))
        weights.append(float(np.mean(w_list)) if w_list else 0.0)
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or w.sum() <= EPS:
        w = np.ones(len(feature_columns), dtype=float)
    w = w / w.sum()

    hi_c_raw = x_or @ w
    hi_c_q_low = float(np.quantile(hi_c_raw, 0.05))
    hi_c_q_high = float(np.quantile(hi_c_raw, 0.95))

    return HIFitState(
        feature_columns=tuple(feature_columns),
        increasing_features=tuple(increasing_features),
        train_bearings=train_bearings,
        scaler_method=scaler_method,
        scaler=scaler,
        hi_a_q_low=hi_a_q_low,
        hi_a_q_high=hi_a_q_high,
        hi_b_references=refs,
        hi_c_weights=w,
        hi_c_q_low=hi_c_q_low,
        hi_c_q_high=hi_c_q_high,
    )


def transform_health_indicators(df: pd.DataFrame, state: HIFitState) -> pd.DataFrame:
    """Apply fitted HI transforms; does not use RUL."""
    out = df.copy()
    cols = list(state.feature_columns)

    # HI-A / HI-C path via robust scaling + orientation
    scaled = state.scaler.transform(out)
    x = scaled.loc[:, cols].to_numpy(dtype=float)
    x_or = _orient_scaled_matrix(x, cols, state.increasing_features)

    hi_a_raw = x_or.mean(axis=1)
    out["candidate_HI_A"] = _affine_01(hi_a_raw, state.hi_a_q_low, state.hi_a_q_high)

    hi_c_raw = x_or @ state.hi_c_weights
    out["candidate_HI_C"] = _affine_01(hi_c_raw, state.hi_c_q_low, state.hi_c_q_high)

    # HI-B: train-reference percentiles on raw features, then orient (vectorized)
    raw = out.loc[:, cols].to_numpy(dtype=float)
    pct = np.zeros_like(raw)
    for j, col in enumerate(cols):
        ref = np.sort(np.asarray(state.hi_b_references[col], dtype=float))
        if ref.size == 0:
            pct[:, j] = np.nan
        else:
            # fraction of ref <= x  == searchsorted side='right' / n
            pct[:, j] = np.searchsorted(ref, raw[:, j], side="right") / float(ref.size)
        if col in state.increasing_features:
            # high percentile of degradation feature → unhealthy → low HI
            pct[:, j] = 1.0 - pct[:, j]
    out["candidate_HI_B"] = np.clip(pct.mean(axis=1), 0.0, 1.0)

    return out


def fit_transform_health_indicators(
    df: pd.DataFrame,
    train_bearings: Sequence[str],
    feature_columns: Sequence[str],
    **kwargs,
) -> tuple[pd.DataFrame, HIFitState]:
    state = fit_health_indicators(
        df, train_bearings=train_bearings, feature_columns=feature_columns, **kwargs
    )
    return transform_health_indicators(df, state), state


def describe_hi_methods() -> dict:
    """Machine-readable methodology summary."""
    return {
        "orientation": "healthy≈1, degraded≈0",
        "uses_RUL_as_input": False,
        "HI_A": {
            "name": "equal_weight_robust_baseline",
            "steps": [
                "RobustScaler fit on training bearings only",
                "Orient increasing-with-degradation features by negation",
                "Equal-weight mean aggregation (explicit baseline)",
                "Affine map to [0,1] using training 5th/95th percentiles of aggregate",
            ],
        },
        "HI_B": {
            "name": "train_percentile_aggregation",
            "steps": [
                "Empirical CDF per feature from training raw values only",
                "For increasing features: oriented = 1 - train_percentile",
                "Equal-weight mean of oriented percentiles (already ~[0,1])",
            ],
        },
        "HI_C": {
            "name": "monotonicity_aware_weighted_robust",
            "steps": [
                "RobustScaler fit on training bearings only",
                "Orient increasing features by negation",
                "Weights ∝ mean |Spearman(feature, time)| over training bearings only",
                "Weighted sum + training 5th/95th affine map to [0,1]",
            ],
            "notes": "Weights are not learned from RUL; no supervised HI model.",
        },
    }
