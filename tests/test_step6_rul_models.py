"""Tests for STEP 6 RUL modeling components."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest


from src.models.baselines import LinearElapsedBaseline, MeanRULBaseline
from src.models.classical_rul import make_hist_gradient_boosting, make_random_forest
from src.models.lstm_rul import LSTMRULModel
from src.models.sequences import (
    assert_no_future_leakage,
    build_bearing_sequences,
    build_multi_bearing_sequences,
)
from src.rul.splits import DEFAULT_LEARNING_BEARINGS, leave_one_bearing_out
from src.training.metrics_rul import (
    comprehensive_metrics,
    error_stats,
    life_stage_masks,
    mae,
    mape_safe,
    phm_asymmetric_score,
    r2_score,
    rmse,
    stage_metrics,
)
from src.training.train_rul import maintenance_warning_metrics


def test_mean_baseline_predicts_train_mean():
    y = np.array([10.0, 20.0, 30.0])
    m = MeanRULBaseline().fit(y)
    pred = m.predict(4)
    assert np.allclose(pred, 20.0)


def test_linear_baseline_nonnegative():
    x = np.arange(10, dtype=float)
    y = 100 - 5 * x
    m = LinearElapsedBaseline().fit(x, y)
    pred = m.predict(np.array([0.0, 50.0, 100.0]))
    assert np.all(pred >= 0)


def test_sequence_no_cross_bearing():
    rows = []
    for b, n in [("B1", 15), ("B2", 12)]:
        for t in range(1, n + 1):
            rows.append(
                {
                    "bearing_id": b,
                    "measurement_index": t,
                    "elapsed_seconds": (t - 1) * 10,
                    "f1": float(t),
                    "RUL_seconds": float((n - t) * 10),
                }
            )
    df = pd.DataFrame(rows)
    seq = build_multi_bearing_sequences(df, ["f1"], "RUL_seconds", window=5)
    # each sequence belongs to one bearing; check no mixed windows by verifying
    # feature values are contiguous integers within each sample
    for i in range(len(seq.X)):
        window_vals = seq.X[i, :, 0]
        assert np.all(np.diff(window_vals) == 1.0)


def test_sequence_no_future_target_alignment():
    df = pd.DataFrame(
        {
            "bearing_id": ["B"] * 10,
            "measurement_index": list(range(1, 11)),
            "elapsed_seconds": [i * 10 for i in range(10)],
            "f1": np.arange(10, dtype=float),
            "RUL_seconds": np.arange(90, -1, -10, dtype=float),
        }
    )
    seq = build_bearing_sequences(df, ["f1"], "RUL_seconds", window=3)
    # first sequence ends at index 3 (1-based), RUL should be 70
    assert seq.measurement_index[0] == 3
    assert seq.y[0] == pytest.approx(70.0)
    # input uses only first 3 feature values 0,1,2
    assert seq.X[0, :, 0].tolist() == [0.0, 1.0, 2.0]


def test_assert_no_future_leakage():
    assert_no_future_leakage(window=5, n_rows=10)
    assert_no_future_leakage(window=10, n_rows=10)
    assert_no_future_leakage(window=15, n_rows=10)


def test_classical_models_fit_predict_shape():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(50, 4))
    y_train = np.linspace(1000, 0, 50)
    X_test = rng.normal(size=(10, 4))

    rf = make_random_forest(seed=42).fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    assert rf_pred.shape == (10,)
    assert np.all(rf_pred >= 0)

    hgbr = make_hist_gradient_boosting(seed=42).fit(X_train, y_train)
    hgbr_pred = hgbr.predict(X_test)
    assert hgbr_pred.shape == (10,)
    assert np.all(hgbr_pred >= 0)


def test_lstm_model_fit_predict_shape():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 10, 3))
    y_train = np.linspace(1000, 0, 40)
    X_test = rng.normal(size=(8, 10, 3))

    lstm = LSTMRULModel(
        window=10,
        hidden_size=8,
        max_epochs=2,
        batch_size=16,
        seed=42,
        device="cpu",
    )
    lstm.fit(X_train, y_train)
    pred = lstm.predict(X_test)
    assert pred.shape == (8,)
    assert np.all(pred >= 0)


def test_deterministic_seeds_reproducibility():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(30, 4))
    y_train = np.linspace(500, 0, 30)
    X_test = rng.normal(size=(5, 4))

    rf1 = make_random_forest(seed=42).fit(X_train, y_train).predict(X_test)
    rf2 = make_random_forest(seed=42).fit(X_train, y_train).predict(X_test)
    assert np.allclose(rf1, rf2)

    X_seq_tr = rng.normal(size=(30, 5, 4))
    X_seq_te = rng.normal(size=(5, 5, 4))
    lstm1 = LSTMRULModel(window=5, hidden_size=8, max_epochs=2, seed=42).fit(X_seq_tr, y_train).predict(X_seq_te)
    lstm2 = LSTMRULModel(window=5, hidden_size=8, max_epochs=2, seed=42).fit(X_seq_tr, y_train).predict(X_seq_te)
    assert np.allclose(lstm1, lstm2)


def test_phm_score_penalizes_late_more():
    y_true = np.array([10.0, 10.0])
    early = np.array([5.0, 5.0])   # Er = -5
    late = np.array([15.0, 15.0])  # Er = +5
    s_early = phm_asymmetric_score(y_true, early)
    s_late = phm_asymmetric_score(y_true, late)
    assert s_late > s_early


def test_mae_rmse_r2():
    yt = np.array([0.0, 10.0, 20.0])
    yp = np.array([0.0, 10.0, 30.0])
    assert mae(yt, yp) == pytest.approx(10 / 3)
    assert rmse(yt, yp) == pytest.approx(np.sqrt((0 + 0 + 100) / 3))
    assert r2_score(yt, yp) == pytest.approx(1.0 - (100.0 / 200.0))


def test_life_stage_masks_and_metrics():
    y_true = np.arange(100, 0, -1, dtype=float)
    masks = life_stage_masks(y_true)
    assert "early" in masks and "mid" in masks and "late" in masks
    # Disjoint partition
    assert (masks["early"] & masks["mid"]).sum() == 0
    assert (masks["mid"] & masks["late"]).sum() == 0
    assert (masks["early"] & masks["late"]).sum() == 0
    assert (masks["early"] | masks["mid"] | masks["late"]).sum() == 100

    y_pred = y_true + 5.0
    st = stage_metrics(y_true, y_pred)
    assert st["early_MAE"] == pytest.approx(5.0)
    assert st["mid_MAE"] == pytest.approx(5.0)
    assert st["late_MAE"] == pytest.approx(5.0)


def test_comprehensive_metrics_keys():
    yt = np.linspace(1000, 0, 50)
    yp = yt + np.random.default_rng(0).normal(0, 50, size=50)
    m = comprehensive_metrics(yt, yp)
    for k in ["MAE", "RMSE", "R2", "PHM_score", "early_MAE", "mid_MAE", "late_MAE", "bias", "max_absolute_error"]:
        assert k in m


def test_maintenance_warning_metrics():
    idx = np.arange(1, 21)
    y_true = np.linspace(2000, 0, 20)
    # Predicted drops below 500s at step 15 and stays below
    y_pred = np.array([1000.0] * 14 + [400.0] * 6)
    maint = maintenance_warning_metrics(
        measurement_index=idx,
        y_true_s=y_true,
        y_pred_s=y_pred,
        horizon_s=500.0,
        sustain=3,
    )
    assert maint["first_pred_below_horizon_index"] == 15
    assert maint["first_sustained_pred_below_horizon_index"] == 15
    assert maint["failure_measurement_index"] == 20
    assert maint["warning_lead_measurements_vs_failure"] == 5


def test_lobo_structure_for_training():
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    assert len(folds) == 6
    held = [f.held_out_bearing for f in folds]
    assert sorted(held) == sorted(DEFAULT_LEARNING_BEARINGS)
    for f in folds:
        assert f.held_out_bearing not in f.train_bearings


def test_prediction_schema_if_present():
    path = "experiments/results/models/all_predictions.csv"
    try:
        df = pd.read_csv(path, nrows=5)
    except FileNotFoundError:
        pytest.skip("STEP6 predictions not generated yet")
    required = {
        "model",
        "input_config",
        "fold",
        "bearing_id",
        "measurement_index",
        "actual_rul_seconds",
        "predicted_rul_seconds",
        "error_seconds",
    }
    assert required.issubset(df.columns)


def test_nested_lobo_splits_properties():
    from src.rul.splits import nested_leave_one_bearing_out

    nested_folds = nested_leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    assert len(nested_folds) == 6

    for nf in nested_folds:
        # Outer test is strictly isolated
        assert nf.outer_test_bearing not in nf.outer_train_bearings
        assert nf.outer_test_bearing not in nf.inner_train_bearings
        assert nf.outer_test_bearing != nf.inner_val_bearing

        # Inner val is in outer train but not inner train
        assert nf.inner_val_bearing in nf.outer_train_bearings
        assert nf.inner_val_bearing not in nf.inner_train_bearings
        assert len(nf.inner_train_bearings) == 4
        assert len(nf.outer_train_bearings) == 5

        # Disjoint partition
        assert set(nf.inner_train_bearings) | {nf.inner_val_bearing} == set(nf.outer_train_bearings)


def test_nested_lstm_training_with_explicit_val():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(30, 5, 2))
    y_tr = np.linspace(300, 0, 30)
    X_val = rng.normal(size=(10, 5, 2))
    y_val = np.linspace(200, 0, 10)
    X_test = rng.normal(size=(5, 5, 2))

    lstm = LSTMRULModel(window=5, hidden_size=8, max_epochs=3, seed=42)
    lstm.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
    pred = lstm.predict(X_test)
    assert pred.shape == (5,)
    assert np.all(pred >= 0)
    assert len(lstm.history_["val_loss"]) > 0


def test_step6_1_audit_files_if_present():
    audit_dir = Path("experiments/results/models/step6_1_validation_audit")
    if not audit_dir.is_dir():
        pytest.skip("STEP 6.1 audit directory not found")

    pred_path = audit_dir / "corrected_predictions.csv"
    if pred_path.is_file():
        df = pd.read_csv(pred_path, nrows=5)
        required = {
            "model",
            "input_config",
            "fold",
            "bearing_id",
            "measurement_index",
            "actual_rul_seconds",
            "predicted_rul_seconds",
            "error_seconds",
        }
        assert required.issubset(df.columns)

    lifetime_path = audit_dir / "lifetime_distribution.csv"
    if lifetime_path.is_file():
        ldf = pd.read_csv(lifetime_path)
        assert set(ldf["bearing_id"]) == set(DEFAULT_LEARNING_BEARINGS)
        assert "total_hours" in ldf.columns


