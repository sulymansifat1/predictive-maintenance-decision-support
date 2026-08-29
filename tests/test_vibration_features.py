"""Unit tests for STEP-4 vibration features and extraction helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.extract_pronostia_features import (
    FEATURE_COLUMNS,
    list_acc_files_sorted,
    load_acceleration_csv,
    parse_acc_index,
)
from src.features.vibration_features import (
    compute_channel_features,
    signal_crest_factor,
    signal_kurtosis_fisher,
    signal_mean,
    signal_peak,
    signal_peak_to_peak,
    signal_rms,
    signal_std,
)


def test_rms_matches_definition():
    x = np.array([3.0, 4.0, 0.0, -3.0], dtype=float)
    expected = math.sqrt(np.mean(x**2))
    assert signal_rms(x) == pytest.approx(expected)


def test_std_population():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    assert signal_std(x) == pytest.approx(float(np.std(x, ddof=0)))


def test_peak_to_peak():
    x = np.array([-2.0, 0.5, 3.0], dtype=float)
    assert signal_peak_to_peak(x) == pytest.approx(5.0)


def test_crest_factor():
    x = np.array([0.0, 2.0, -2.0, 1.0], dtype=float)
    peak = 2.0
    rms = math.sqrt(np.mean(x**2))
    assert signal_peak(x) == pytest.approx(peak)
    assert signal_crest_factor(x) == pytest.approx(peak / rms)


def test_crest_factor_zero_rms_is_nan():
    x = np.zeros(10)
    assert math.isnan(signal_crest_factor(x))


def test_kurtosis_fisher_gaussian_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=50_000)
    k = signal_kurtosis_fisher(x)
    assert abs(k) < 0.05


def test_kurtosis_fisher_constant_is_nan():
    assert math.isnan(signal_kurtosis_fisher(np.ones(20)))


def test_compute_channel_features_keys():
    feats = compute_channel_features(np.array([1.0, -1.0, 0.5, -0.5]))
    for key in (
        "mean",
        "std",
        "rms",
        "min",
        "max",
        "peak",
        "peak_to_peak",
        "kurtosis",
        "crest_factor",
    ):
        assert key in feats


def test_parse_acc_index_and_sort(tmp_path: Path):
    # Create files in non-chronological filesystem-ish names order
    names = ["acc_00010.csv", "acc_00002.csv", "acc_00001.csv"]
    for name in names:
        (tmp_path / name).write_text("0,0,0,0,0.1,0.2\n", encoding="utf-8")
    (tmp_path / "temp_00001.csv").write_text("0,0,0,0,20\n", encoding="utf-8")
    (tmp_path / "readme.txt").write_text("x", encoding="utf-8")

    assert parse_acc_index(Path("acc_00012.csv")) == 12
    assert parse_acc_index(Path("temp_00001.csv")) is None

    ordered = list_acc_files_sorted(tmp_path)
    assert [i for i, _ in ordered] == [1, 2, 10]


def test_load_acceleration_csv_columns(tmp_path: Path):
    p = tmp_path / "acc_00001.csv"
    p.write_text(
        "1,2,3,4,0.5,-0.25\n1,2,3,5,0.0,0.25\n",
        encoding="utf-8",
    )
    h, v, meta = load_acceleration_csv(p)
    assert meta["n_rows"] == 2
    assert h.tolist() == pytest.approx([0.5, 0.0])
    assert v.tolist() == pytest.approx([-0.25, 0.25])


def test_malformed_file_raises(tmp_path: Path):
    p = tmp_path / "acc_00001.csv"
    p.write_text("1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_acceleration_csv(p)


def test_feature_table_schema_if_present():
    path = Path("experiments/results/features/pronostia_learning_features.csv")
    if not path.is_file():
        pytest.skip("feature table not generated yet")
    df = pd.read_csv(path, nrows=5)
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert list(df.columns)[:4] == [
        "bearing_id",
        "measurement_index",
        "elapsed_seconds",
        "original_file_name",
    ]
