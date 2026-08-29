"""Tests for leakage-safe scaling, LOBO splits, and HI construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.rul.health_indicator import (
    fit_health_indicators,
    transform_health_indicators,
)
from src.rul.scaling import BearingFeatureScaler, assert_scaler_ignores_held_out
from src.rul.splits import (
    DEFAULT_LEARNING_BEARINGS,
    leave_one_bearing_out,
    validate_lobo_folds,
)


def _toy_df() -> pd.DataFrame:
    rows = []
    for b_i, b in enumerate(["BearingA", "BearingB", "BearingC"]):
        for t in range(1, 21):
            # degradation-like increasing feature
            rows.append(
                {
                    "bearing_id": b,
                    "measurement_index": t,
                    "elapsed_seconds": (t - 1) * 10,
                    "feat1": 0.1 * t + 0.01 * b_i + np.random.default_rng(t + b_i).normal(0, 0.01),
                    "feat2": 0.05 * t + 0.1 * b_i,
                }
            )
    return pd.DataFrame(rows)


def test_scaler_fit_only_on_train_bearings():
    df = _toy_df()
    train = ["BearingA", "BearingB"]
    held = "BearingC"
    s = BearingFeatureScaler(feature_columns=["feat1", "feat2"], method="robust")
    s.fit(df, train_bearings=train)
    assert held not in s.train_bearings
    assert set(s.train_bearings) == set(train)
    # transform held-out works without refit
    out = s.transform(df[df["bearing_id"] == held])
    assert len(out) == 20
    assert np.isfinite(out[["feat1", "feat2"]].to_numpy()).all()


def test_scaler_params_ignore_held_out_rows():
    df = _toy_df()
    train = ["BearingA", "BearingB"]
    assert_scaler_ignores_held_out(
        df,
        feature_columns=["feat1", "feat2"],
        train_bearings=train,
        held_out_bearing="BearingC",
        method="robust",
    )


def test_scaler_not_fitted_raises():
    s = BearingFeatureScaler(feature_columns=["feat1"], method="standard")
    with pytest.raises(Exception):
        s.transform(_toy_df())


def test_lobo_no_overlap_and_each_once():
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    validate_lobo_folds(folds, DEFAULT_LEARNING_BEARINGS)
    held = [f.held_out_bearing for f in folds]
    assert len(held) == 6
    assert len(set(held)) == 6
    for f in folds:
        assert f.held_out_bearing not in f.train_bearings
        assert len(f.train_bearings) == 5


def test_lobo_deterministic():
    a = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    b = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    assert [f.held_out_bearing for f in a] == [f.held_out_bearing for f in b]
    assert [f.fold_id for f in a] == list(range(1, 7))


def test_hi_does_not_require_rul_columns():
    df = _toy_df()
    # no RUL columns present
    assert "RUL_seconds" not in df.columns
    state = fit_health_indicators(
        df,
        train_bearings=["BearingA", "BearingB"],
        feature_columns=["feat1", "feat2"],
        increasing_features=["feat1", "feat2"],
        scaler_method="robust",
    )
    out = transform_health_indicators(df, state)
    for col in ("candidate_HI_A", "candidate_HI_B", "candidate_HI_C"):
        assert col in out.columns
        assert np.isfinite(out[col]).all()
        assert out[col].min() >= -1e-9
        assert out[col].max() <= 1 + 1e-9


def test_hi_orientation_healthy_high_on_increasing_feature():
    # Pure increasing feature over time → oriented HI should tend to decrease
    rows = []
    for t in range(1, 51):
        rows.append(
            {
                "bearing_id": "T1",
                "measurement_index": t,
                "elapsed_seconds": (t - 1) * 10,
                "feat1": float(t),
            }
        )
    for t in range(1, 51):
        rows.append(
            {
                "bearing_id": "T2",
                "measurement_index": t,
                "elapsed_seconds": (t - 1) * 10,
                "feat1": float(t) * 0.9,
            }
        )
    df = pd.DataFrame(rows)
    state = fit_health_indicators(
        df,
        train_bearings=["T1", "T2"],
        feature_columns=["feat1"],
        increasing_features=["feat1"],
    )
    out = transform_health_indicators(df[df["bearing_id"] == "T1"], state)
    early = out["candidate_HI_A"].iloc[:5].mean()
    late = out["candidate_HI_A"].iloc[-5:].mean()
    assert early > late


def test_dataset_schema_if_present():
    path = "experiments/results/rul/pronostia_learning_rul_dataset.csv"
    try:
        df = pd.read_csv(path, nrows=3)
    except FileNotFoundError:
        pytest.skip("STEP5 dataset not generated yet")
    required = {
        "bearing_id",
        "measurement_index",
        "elapsed_seconds",
        "original_file_name",
        "candidate_HI_A",
        "candidate_HI_B",
        "candidate_HI_C",
        "RUL_measurements",
        "RUL_seconds",
        "RUL_minutes",
        "RUL_hours",
        "horizontal_kurtosis",
        "horizontal_peak",
        "horizontal_rms",
    }
    assert required.issubset(set(df.columns))
    assert "N" not in df.columns
    assert "n_measurements" not in df.columns
