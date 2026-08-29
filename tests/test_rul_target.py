"""Tests for RUL ground-truth construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.rul.rul_target import (
    RULTargetError,
    attach_rul_to_bearing_frame,
    build_rul_series,
    compute_rul_from_index,
    validate_rul_series,
)


def test_rul_calculation_basic():
    r = compute_rul_from_index(1, n_measurements=100, measurement_interval_s=10)
    assert r["RUL_measurements"] == 99
    assert r["RUL_seconds"] == 990
    assert r["RUL_minutes"] == pytest.approx(16.5)
    assert r["RUL_hours"] == pytest.approx(990 / 3600)


def test_final_rul_zero():
    series = build_rul_series(list(range(1, 11)), measurement_interval_s=10)
    validate_rul_series(series)
    assert series.rul_measurements[-1] == 0
    assert series.rul_seconds[-1] == 0


def test_rul_never_negative():
    series = build_rul_series(list(range(1, 6)), measurement_interval_s=10)
    assert np.all(series.rul_measurements >= 0)
    assert np.all(series.rul_seconds >= 0)


def test_time_conversion():
    series = build_rul_series([1, 2, 3], measurement_interval_s=10)
    assert np.allclose(series.rul_seconds, series.rul_measurements * 10)
    assert np.allclose(series.rul_minutes, series.rul_seconds / 60)
    assert np.allclose(series.rul_hours, series.rul_seconds / 3600)


def test_invalid_out_of_order_sequence():
    with pytest.raises(RULTargetError):
        build_rul_series([1, 3, 2], n_measurements=3)


def test_invalid_index_out_of_range():
    with pytest.raises(RULTargetError):
        compute_rul_from_index(0, n_measurements=5)
    with pytest.raises(RULTargetError):
        compute_rul_from_index(6, n_measurements=5)


def test_attach_rul_to_bearing_frame_endpoint():
    df = pd.DataFrame(
        {
            "bearing_id": ["B"] * 5,
            "measurement_index": [1, 2, 3, 4, 5],
            "elapsed_seconds": [0, 10, 20, 30, 40],
            "horizontal_rms": np.linspace(0.1, 1.0, 5),
        }
    )
    out = attach_rul_to_bearing_frame(df)
    assert out["RUL_measurements"].iloc[-1] == 0
    assert out["RUL_measurements"].iloc[0] == 4
    assert list(out["RUL_measurements"]) == [4, 3, 2, 1, 0]
