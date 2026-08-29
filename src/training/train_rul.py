"""STEP 6 LOBO RUL training/evaluation pipeline.

Leakage rules:
- split unit = bearing_id
- scaler / HI fit on training bearings only
- no Test_set / Full_Test_Set
- no model hyperparameter search on held-out bearing
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.baselines import LinearElapsedBaseline, MeanRULBaseline
from src.models.classical_rul import make_hist_gradient_boosting, make_random_forest
from src.models.lstm_rul import LSTMRULModel
from src.models.sequences import build_multi_bearing_sequences
from src.rul.health_indicator import fit_health_indicators, transform_health_indicators
from src.rul.rul_target import attach_rul_to_dataset
from src.rul.scaling import BearingFeatureScaler
from src.rul.splits import DEFAULT_LEARNING_BEARINGS, filter_bearings, leave_one_bearing_out
from src.training.metrics_rul import comprehensive_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "experiments" / "results" / "features" / "pronostia_learning_features.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "models"
PLOTS_DIR = OUT_DIR / "plots"

SELECTED_FEATURES = [
    "horizontal_kurtosis",
    "horizontal_peak",
    "horizontal_peak_to_peak",
    "vertical_kurtosis",
    "vertical_peak_to_peak",
    "horizontal_rms",
]
INCREASING_FEATURES = list(SELECTED_FEATURES)

# Analysis-only maintenance horizon (fixed a priori, not tuned on results).
# 30 minutes = 1800 seconds = 180 measurements at 10 s spacing.
MAINTENANCE_HORIZON_SECONDS = 30 * 60
MAINTENANCE_SUSTAIN_COUNT = 5

LSTM_WINDOWS = (10, 30, 60)  # measurements ≈ 100s, 300s, 600s
SEED = 42
# Incremental result paths (resumable LOBO matrix)
PRED_PARTS_DIR = OUT_DIR / "_pred_parts"
METRICS_PARTS_DIR = OUT_DIR / "_metric_parts"


def load_base_dataframe() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_CSV)
    df = df[df["bearing_id"].isin(DEFAULT_LEARNING_BEARINGS)].copy()
    df = attach_rul_to_dataset(df)
    return df.sort_values(["bearing_id", "measurement_index"], kind="mergesort").reset_index(
        drop=True
    )


def prepare_fold_frames(
    df: pd.DataFrame,
    train_bearings: tuple[str, ...],
    held_out: str,
    input_config: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Fit train-only scaler/HI and return transformed train/test frames + feature list."""
    train_df = filter_bearings(df, train_bearings)
    test_df = filter_bearings(df, [held_out])

    meta = {
        "input_config": input_config,
        "train_bearings": list(train_bearings),
        "held_out_bearing": held_out,
        "scaler": "RobustScaler",
        "hi_source": "fold_train_only_HI_B",
    }

    # Always fit HI state on training bearings (never archival all-six HI)
    hi_state = fit_health_indicators(
        df,
        train_bearings=train_bearings,
        feature_columns=SELECTED_FEATURES,
        increasing_features=INCREASING_FEATURES,
        scaler_method="robust",
    )
    train_hi = transform_health_indicators(train_df, hi_state)
    test_hi = transform_health_indicators(test_df, hi_state)

    if input_config == "features":
        feat_cols = list(SELECTED_FEATURES)
        scaler = BearingFeatureScaler(feature_columns=feat_cols, method="robust")
        scaler.fit(train_hi, train_bearings=train_bearings)
        train_x = scaler.transform(train_hi)
        test_x = scaler.transform(test_hi)
        meta["feature_columns"] = feat_cols
        meta["scaler_train_bearings"] = list(scaler.train_bearings)
        return train_x, test_x, feat_cols, meta

    if input_config == "hi_b":
        # HI-B already in [0,1] from train refs; optional scale still train-only
        feat_cols = ["candidate_HI_B"]
        scaler = BearingFeatureScaler(feature_columns=feat_cols, method="robust")
        scaler.fit(train_hi, train_bearings=train_bearings)
        train_x = scaler.transform(train_hi)
        test_x = scaler.transform(test_hi)
        meta["feature_columns"] = feat_cols
        meta["scaler_train_bearings"] = list(scaler.train_bearings)
        return train_x, test_x, feat_cols, meta

    if input_config == "features_hi_b":
        feat_cols = list(SELECTED_FEATURES) + ["candidate_HI_B"]
        scaler = BearingFeatureScaler(feature_columns=feat_cols, method="robust")
        scaler.fit(train_hi, train_bearings=train_bearings)
        train_x = scaler.transform(train_hi)
        test_x = scaler.transform(test_hi)
        meta["feature_columns"] = feat_cols
        meta["scaler_train_bearings"] = list(scaler.train_bearings)
        return train_x, test_x, feat_cols, meta

    raise ValueError(f"unknown input_config {input_config}")


def maintenance_warning_metrics(
    measurement_index: np.ndarray,
    y_true_s: np.ndarray,
    y_pred_s: np.ndarray,
    horizon_s: float = MAINTENANCE_HORIZON_SECONDS,
    sustain: int = MAINTENANCE_SUSTAIN_COUNT,
) -> dict[str, Any]:
    """Analysis-only warning timing (not optimized)."""
    order = np.argsort(measurement_index)
    idx = measurement_index[order]
    pred = y_pred_s[order]
    true = y_true_s[order]
    # first time predicted RUL < horizon
    below = pred < horizon_s
    first_pred = None
    for i, flag in enumerate(below):
        if flag:
            first_pred = int(idx[i])
            break
    # sustained
    first_sustained = None
    run = 0
    for i, flag in enumerate(below):
        run = run + 1 if flag else 0
        if run >= sustain:
            first_sustained = int(idx[i - sustain + 1])
            break
    # actual failure index = max measurement index
    failure_idx = int(idx[-1]) if len(idx) else None
    # actual first true RUL < horizon
    first_true = None
    for i, r in enumerate(true):
        if r < horizon_s:
            first_true = int(idx[i])
            break
    return {
        "maintenance_horizon_seconds": horizon_s,
        "sustain_count": sustain,
        "first_pred_below_horizon_index": first_pred,
        "first_sustained_pred_below_horizon_index": first_sustained,
        "first_true_below_horizon_index": first_true,
        "failure_measurement_index": failure_idx,
        "warning_lead_measurements_vs_failure": (
            None if first_sustained is None or failure_idx is None else failure_idx - first_sustained
        ),
    }


def run_tabular_model_fold(
    model_name: str,
    input_config: str,
    fold_id: int,
    train_bearings: tuple[str, ...],
    held_out: str,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    feat_cols: list[str],
    prep_meta: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    y_train = train_x["RUL_seconds"].to_numpy(dtype=float)
    y_test = test_x["RUL_seconds"].to_numpy(dtype=float)
    X_train = train_x.loc[:, feat_cols].to_numpy(dtype=float)
    X_test = test_x.loc[:, feat_cols].to_numpy(dtype=float)

    if model_name == "mean_rul_baseline":
        model = MeanRULBaseline().fit(y_train)
        pred = model.predict(len(y_test))
        model_cfg = {"type": "mean_rul_baseline", "mean_train_rul_seconds": model.mean_rul_}
    elif model_name == "linear_elapsed_baseline":
        model = LinearElapsedBaseline().fit(
            train_x["elapsed_seconds"].to_numpy(dtype=float), y_train
        )
        pred = model.predict(test_x["elapsed_seconds"].to_numpy(dtype=float))
        model_cfg = {"type": "linear_elapsed_baseline"}
    elif model_name == "random_forest":
        model = make_random_forest(seed=SEED).fit(X_train, y_train)
        pred = model.predict(X_test)
        model_cfg = {"type": "random_forest", "n_estimators": 100, "max_depth": 12, "seed": SEED}
    elif model_name == "hist_gradient_boosting":
        model = make_hist_gradient_boosting(seed=SEED).fit(X_train, y_train)
        pred = model.predict(X_test)
        model_cfg = {
            "type": "hist_gradient_boosting",
            "max_depth": 6,
            "learning_rate": 0.08,
            "max_iter": 200,
            "seed": SEED,
        }
    else:
        raise ValueError(model_name)

    metrics = comprehensive_metrics(y_test, pred)
    maint = maintenance_warning_metrics(
        test_x["measurement_index"].to_numpy(),
        y_test,
        pred,
    )
    pred_df = pd.DataFrame(
        {
            "model": model_name,
            "input_config": input_config,
            "fold": fold_id,
            "bearing_id": held_out,
            "measurement_index": test_x["measurement_index"].to_numpy(),
            "actual_rul_seconds": y_test,
            "predicted_rul_seconds": pred,
            "error_seconds": pred - y_test,
        }
    )
    row = {
        "model": model_name,
        "input_config": input_config,
        "fold": fold_id,
        "bearing_id": held_out,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "PHM_score": metrics["PHM_score"],
        "MAPE_safe_eps1s": metrics["MAPE_safe_eps1s"],
        "early_MAE": metrics["early_MAE"],
        "mid_MAE": metrics["mid_MAE"],
        "late_MAE": metrics["late_MAE"],
        "early_RMSE": metrics["early_RMSE"],
        "mid_RMSE": metrics["mid_RMSE"],
        "late_RMSE": metrics["late_RMSE"],
        "bias": metrics["bias"],
        "max_absolute_error": metrics["max_absolute_error"],
        "pct_within_10pct": metrics["pct_within_10pct"],
        "pct_within_20pct": metrics["pct_within_20pct"],
        "pct_within_30pct": metrics["pct_within_30pct"],
        "mean_error": metrics["mean_error"],
        "median_error": metrics["median_error"],
        "error_std": metrics["error_std"],
        **{f"maint_{k}": v for k, v in maint.items()},
        "prep": json.dumps(prep_meta),
        "model_config": json.dumps(model_cfg),
    }
    return pred_df, row


def run_lstm_fold(
    input_config: str,
    fold_id: int,
    train_bearings: tuple[str, ...],
    held_out: str,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    feat_cols: list[str],
    prep_meta: dict[str, Any],
    window: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model_name = f"lstm_w{window}"
    train_seq = build_multi_bearing_sequences(
        train_x, feature_cols=feat_cols, target_col="RUL_seconds", window=window
    )
    test_seq = build_multi_bearing_sequences(
        test_x, feature_cols=feat_cols, target_col="RUL_seconds", window=window
    )
    if train_seq.X.shape[0] == 0 or test_seq.X.shape[0] == 0:
        empty = pd.DataFrame(
            columns=[
                "model",
                "input_config",
                "fold",
                "bearing_id",
                "measurement_index",
                "actual_rul_seconds",
                "predicted_rul_seconds",
                "error_seconds",
            ]
        )
        row = {
            "model": model_name,
            "input_config": input_config,
            "fold": fold_id,
            "bearing_id": held_out,
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "R2": float("nan"),
            "PHM_score": float("nan"),
            "error": "insufficient_sequence_length",
        }
        return empty, row

    lstm = LSTMRULModel(
        name=model_name,
        window=window,
        hidden_size=16,
        max_epochs=12,
        patience=3,
        batch_size=256,
        lr=2e-3,
        seed=SEED,
        device="cpu",
    )
    lstm.fit(train_seq.X, train_seq.y)
    pred = lstm.predict(test_seq.X)
    y_test = test_seq.y
    metrics = comprehensive_metrics(y_test, pred)
    maint = maintenance_warning_metrics(
        test_seq.measurement_index, y_test, pred
    )
    pred_df = pd.DataFrame(
        {
            "model": model_name,
            "input_config": input_config,
            "fold": fold_id,
            "bearing_id": test_seq.bearing_id,
            "measurement_index": test_seq.measurement_index,
            "actual_rul_seconds": y_test,
            "predicted_rul_seconds": pred,
            "error_seconds": pred - y_test,
        }
    )
    row = {
        "model": model_name,
        "input_config": input_config,
        "fold": fold_id,
        "bearing_id": held_out,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "PHM_score": metrics["PHM_score"],
        "MAPE_safe_eps1s": metrics["MAPE_safe_eps1s"],
        "early_MAE": metrics["early_MAE"],
        "mid_MAE": metrics["mid_MAE"],
        "late_MAE": metrics["late_MAE"],
        "early_RMSE": metrics["early_RMSE"],
        "mid_RMSE": metrics["mid_RMSE"],
        "late_RMSE": metrics["late_RMSE"],
        "bias": metrics["bias"],
        "max_absolute_error": metrics["max_absolute_error"],
        "pct_within_10pct": metrics["pct_within_10pct"],
        "pct_within_20pct": metrics["pct_within_20pct"],
        "pct_within_30pct": metrics["pct_within_30pct"],
        "mean_error": metrics["mean_error"],
        "median_error": metrics["median_error"],
        "error_std": metrics["error_std"],
        **{f"maint_{k}": v for k, v in maint.items()},
        "prep": json.dumps({**prep_meta, "lstm_window": window}),
        "model_config": json.dumps(lstm.config()),
    }
    return pred_df, row


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["MAE", "RMSE", "R2", "PHM_score", "early_MAE", "mid_MAE", "late_MAE", "bias"]
    rows = []
    for (model, cfg), g in metrics_df.groupby(["model", "input_config"], sort=False):
        row: dict[str, Any] = {"model": model, "input_config": cfg, "n_folds": len(g)}
        for k in keys:
            if k not in g.columns:
                continue
            vals = pd.to_numeric(g[k], errors="coerce")
            row[f"{k}_mean"] = float(vals.mean())
            row[f"{k}_median"] = float(vals.median())
            row[f"{k}_std"] = float(vals.std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def select_model(summary: pd.DataFrame, metrics_df: pd.DataFrame) -> dict[str, Any]:
    """Transparent multi-criteria selection (not complexity-max)."""
    if summary.empty:
        return {"selected": None, "reason": "no results"}

    work = summary.copy()
    # Prefer lower MAE/RMSE/PHM, higher consistency (lower MAE std), lower late MAE
    for col, direction in [
        ("MAE_median", 1),
        ("RMSE_median", 1),
        ("PHM_score_median", 1),
        ("MAE_std", 1),
        ("late_MAE_median", 1),
    ]:
        if col not in work.columns:
            work[col] = np.nan

    def _rank(series: pd.Series, higher_better: bool = False) -> pd.Series:
        return series.rank(ascending=not higher_better, method="average")

    # Complexity: lower is better (baseline simplest; do not prefer LSTM for complexity alone)
    complexity = work["model"].map(
        lambda m: 0 if "baseline" in str(m) else (2 if str(m).startswith("lstm") else 1)
    )
    work["score"] = (
        0.30 * _rank(work["MAE_median"])
        + 0.20 * _rank(work["RMSE_median"])
        + 0.15 * _rank(work["PHM_score_median"])
        + 0.15 * _rank(work["MAE_std"])
        + 0.15 * _rank(work["late_MAE_median"])
        + 0.05 * _rank(complexity.astype(float))
    )
    work = work.sort_values("score", kind="mergesort")
    best = work.iloc[0]
    return {
        "selected_model": best["model"],
        "selected_input_config": best["input_config"],
        "selection_score": float(best["score"]),
        "metrics": {
            "MAE_median": float(best.get("MAE_median", np.nan)),
            "RMSE_median": float(best.get("RMSE_median", np.nan)),
            "PHM_score_median": float(best.get("PHM_score_median", np.nan)),
            "MAE_std": float(best.get("MAE_std", np.nan)),
            "late_MAE_median": float(best.get("late_MAE_median", np.nan)),
        },
        "rule": {
            "weights": {
                "MAE_median": 0.30,
                "RMSE_median": 0.20,
                "PHM_score_median": 0.15,
                "MAE_std_consistency": 0.15,
                "late_MAE_median": 0.15,
                "lower_complexity": 0.05,
            },
            "note": "Lower rank-sum score is better. Not selected by complexity alone.",
        },
        "ranking_table": work[
            ["model", "input_config", "MAE_median", "RMSE_median", "PHM_score_median", "MAE_std", "late_MAE_median", "score"]
        ].to_dict(orient="records"),
    }


def generate_plots(pred_df: pd.DataFrame, metrics_df: pd.DataFrame, best: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Actual vs predicted for best model each bearing
    bm, bc = best["selected_model"], best["selected_input_config"]
    sub = pred_df[(pred_df["model"] == bm) & (pred_df["input_config"] == bc)]
    if not sub.empty:
        for b in DEFAULT_LEARNING_BEARINGS:
            g = sub[sub["bearing_id"] == b].sort_values("measurement_index")
            if g.empty:
                continue
            fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
            ax.plot(g["measurement_index"], g["actual_rul_seconds"] / 3600, label="actual", lw=1.5)
            ax.plot(g["measurement_index"], g["predicted_rul_seconds"] / 3600, label="predicted", lw=1.2)
            ax.set_title(f"{bm} / {bc} — held-out {b}")
            ax.set_xlabel("Measurement index")
            ax.set_ylabel("RUL (hours)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(PLOTS_DIR / f"pred_vs_actual_{bm}_{bc}_{b}.png")
            plt.close(fig)

        # 2 best trajectories overlay
        fig, ax = plt.subplots(figsize=(11, 5), dpi=140)
        for b in DEFAULT_LEARNING_BEARINGS:
            g = sub[sub["bearing_id"] == b].sort_values("measurement_index")
            if g.empty:
                continue
            ax.plot(g["measurement_index"], g["predicted_rul_seconds"] / 3600, label=f"pred {b}", lw=1.1)
        ax.set_title(f"Best model predicted RUL trajectories: {bm} / {bc}")
        ax.set_xlabel("Measurement index")
        ax.set_ylabel("Predicted RUL (hours)")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "best_model_prediction_trajectories.png")
        plt.close(fig)

        # 3 error vs actual RUL
        fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
        ax.scatter(
            sub["actual_rul_seconds"] / 3600,
            sub["error_seconds"] / 3600,
            s=4,
            alpha=0.25,
        )
        ax.axhline(0, color="k", lw=1)
        ax.set_xlabel("Actual RUL (hours)")
        ax.set_ylabel("Error pred-actual (hours)")
        ax.set_title(f"Error vs actual RUL — {bm}/{bc}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "error_vs_actual_rul_best.png")
        plt.close(fig)

    # Aggregate comparison plots from metrics
    if metrics_df.empty:
        return
    summary = summarize_metrics(metrics_df)

    def _bar(metric: str, fname: str, title: str) -> None:
        if f"{metric}_median" not in summary.columns:
            return
        fig, ax = plt.subplots(figsize=(12, 5), dpi=140)
        labels = summary["model"] + "\n" + summary["input_config"]
        ax.bar(range(len(summary)), summary[f"{metric}_median"], yerr=summary.get(f"{metric}_std"), capsize=3)
        ax.set_xticks(range(len(summary)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(f"{metric} (median over LOBO)")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / fname)
        plt.close(fig)

    _bar("MAE", "model_comparison_mae.png", "Model comparison by median MAE (seconds)")
    _bar("RMSE", "model_comparison_rmse.png", "Model comparison by median RMSE (seconds)")

    # Early/mid/late for best
    g = metrics_df[(metrics_df["model"] == bm) & (metrics_df["input_config"] == bc)]
    if not g.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
        means = [g["early_MAE"].mean(), g["mid_MAE"].mean(), g["late_MAE"].mean()]
        ax.bar(["early", "mid", "late"], means)
        ax.set_ylabel("MAE (seconds)")
        ax.set_title(f"Life-stage MAE — {bm}/{bc}")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "life_stage_mae_best.png")
        plt.close(fig)

    # Ablation for RF
    for model in ["random_forest", "hist_gradient_boosting", "lstm_w30"]:
        gg = summary[summary["model"] == model]
        if gg.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
        order = ["features", "hi_b", "features_hi_b"]
        gg = gg.set_index("input_config").reindex(order).dropna(subset=["MAE_median"])
        ax.bar(gg.index.astype(str), gg["MAE_median"])
        ax.set_ylabel("Median MAE (s)")
        ax.set_title(f"Ablation features vs HI — {model}")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"ablation_{model}.png")
        plt.close(fig)

    # Classical vs LSTM (features config)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    rows = summary[summary["input_config"] == "features"]
    if not rows.empty:
        ax.bar(rows["model"], rows["MAE_median"])
        ax.set_ylabel("Median MAE (s)")
        ax.set_title("Classical vs LSTM (features-only)")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "classical_vs_lstm_features.png")
    plt.close(fig)


def write_report(
    metrics_df: pd.DataFrame,
    summary: pd.DataFrame,
    selection: dict[str, Any],
    leakage: dict[str, Any],
) -> None:
    path = OUT_DIR / "STEP6_RUL_MODELING_REPORT.md"
    lines: list[str] = []
    a = lines.append
    a("# STEP 6 — RUL Prediction Modeling Report")
    a("")
    a("## 1. Objective")
    a("")
    a(
        "Benchmark RUL prediction models on six PRONOSTIA Learning-set bearings using "
        "deterministic leave-one-bearing-out evaluation. No Test_set usage. No maintenance optimization."
    )
    a("")
    a("## 2. Data")
    a("")
    a("- Learning_set bearings only: " + ", ".join(DEFAULT_LEARNING_BEARINGS))
    a("- Features from STEP 4/5 feature table")
    a("- Target: RUL_seconds = (N − t) × 10 from complete RTF trajectories")
    a("")
    a("## 3. Leakage prevention")
    a("")
    a("- Split unit = `bearing_id` (LOBO)")
    a("- Scaler / HI-B fit on training bearings only each fold")
    a("- No row-level random splits")
    a("- No Test_set / Full_Test_Set")
    a(f"- Checks: `{leakage}`")
    a("")
    a("## 4. LOBO protocol")
    a("")
    a("Six folds; each bearing held out exactly once; train on the other five.")
    a("")
    a("## 5. Input configurations")
    a("")
    a("- **features**: six engineered features (RobustScaler, train-only)")
    a("- **hi_b**: fold-wise candidate_HI_B only")
    a("- **features_hi_b**: features + HI-B")
    a("")
    a("## 6. Baseline")
    a("")
    a("- Mean-RUL baseline (train mean RUL)")
    a("- Linear elapsed-time baseline (RUL ~ elapsed_seconds on train)")
    a("")
    a("## 7. Classical models")
    a("")
    a("- RandomForestRegressor (n_estimators=100, max_depth=12, seed=42)")
    a("- HistGradientBoostingRegressor (max_depth=6, lr=0.08, max_iter=200, seed=42)")
    a("")
    a("## 8. LSTM")
    a("")
    a("- PyTorch LSTM, hidden=32, early stopping, CPU")
    a("- Windows: 10 / 30 / 60 measurements (≈100s / 300s / 600s)")
    a("")
    a("## 9. Sequence lengths")
    a("")
    a("| Window (measurements) | Approx duration |")
    a("|----------------------:|----------------:|")
    a("| 10 | 100 s |")
    a("| 30 | 300 s |")
    a("| 60 | 600 s |")
    a("")
    a("## 10. Metrics")
    a("")
    a("- MAE, RMSE, R² on RUL_seconds")
    a("- Safe MAPE with eps=1 s (unstable near RUL=0)")
    a("- PHM asymmetric score on **RUL in hours**: Er=pred−true; exp(−Er/13)−1 if Er<0 else exp(Er/10)−1; sum (hours chosen for numerical stability of classic constants)")
    a("- Life stages from held-out RUL 33rd/66th percentiles (fixed a priori)")
    a(f"- Analysis-only maintenance horizon: {MAINTENANCE_HORIZON_SECONDS}s with sustain={MAINTENANCE_SUSTAIN_COUNT}")
    a("")
    a("## 11. Results (LOBO aggregate)")
    a("")
    if not summary.empty:
        show = summary[
            [c for c in summary.columns if c in {
                "model", "input_config", "MAE_median", "RMSE_median", "R2_median",
                "PHM_score_median", "early_MAE_median", "mid_MAE_median", "late_MAE_median", "MAE_std"
            }]
        ].sort_values("MAE_median")
        a("```")
        a(show.to_string(index=False))
        a("```")
    a("")
    a("## 12. Ablation study")
    a("")
    a("Compare features vs HI-B vs features+HI-B within each model family (see `model_summary.csv` and ablation plots).")
    a("")
    a("## 13. Temporal comparison")
    a("")
    a("Compare RF/HGBR vs LSTM windows under identical LOBO folds and input configs.")
    a("")
    a("## 14. Per-bearing analysis")
    a("")
    if not metrics_df.empty:
        hard = (
            metrics_df.groupby("bearing_id")["MAE"]
            .median()
            .sort_values(ascending=False)
        )
        a("Median MAE by held-out bearing (across all experiments):")
        a("")
        for b, v in hard.items():
            a(f"- {b}: {v:.1f} s")
    a("")
    a("## 15. Model selection")
    a("")
    a(f"**Selected:** `{selection.get('selected_model')}` / `{selection.get('selected_input_config')}`")
    a("")
    a(json.dumps(selection.get("rule", {}), indent=2))
    a("")
    a("## 16. Limitations")
    a("")
    a("- Only six bearings; high inter-bearing variability")
    a("- No hyperparameter search (conservative defaults)")
    a("- MAPE unstable near failure")
    a("- Maintenance horizon is analysis-only, not optimized")
    a("- Test_set not evaluated")
    a("")
    a("## 17. Recommended next step")
    a("")
    a(
        "If a model is sufficiently robust on LOBO, proceed to STEP 7 "
        "maintenance-decision / cost-aware evaluation **with uncertainty** — "
        "not dashboard development. Keep Test_set frozen until protocol is defined."
    )
    a("")
    a("---")
    a("")
    a("## Explicit answers")
    a("")
    # derive answers from summary
    rf = summary[(summary["model"] == "random_forest") & (summary["input_config"] == "features")]
    base = summary[(summary["model"] == "mean_rul_baseline") & (summary["input_config"] == "features")]
    a(
        "**A. Can engineered features predict RUL on unseen bearings?** "
        + (
            f"Partially: RF features median MAE={float(rf['MAE_median'].iloc[0]):.0f}s "
            f"vs mean baseline {float(base['MAE_median'].iloc[0]):.0f}s — improvement over naive baseline "
            "but residual error remains large relative to short-life bearings."
            if len(rf) and len(base)
            else "See model_summary.csv."
        )
    )
    a("")
    # HI ablation for RF
    rf_all = summary[summary["model"] == "random_forest"]
    if len(rf_all) >= 2:
        a("**B. Does HI-B improve RUL prediction?** Compare RF MAE medians by input_config:")
        for _, r in rf_all.iterrows():
            a(f"- {r['input_config']}: MAE_median={r['MAE_median']:.1f}s")
    else:
        a("**B. Does HI-B improve RUL prediction?** See ablation tables.")
    a("")
    lstm = summary[summary["model"].astype(str).str.startswith("lstm")]
    clas = summary[summary["model"].isin(["random_forest", "hist_gradient_boosting"])]
    if len(lstm) and len(clas):
        a(
            f"**C. Does temporal context improve prediction?** "
            f"Best LSTM MAE_median={lstm['MAE_median'].min():.1f}s vs best classical "
            f"{clas['MAE_median'].min():.1f}s (features/ablation configs included)."
        )
    a("")
    a(
        f"**D. Most robust model (selection rule):** "
        f"`{selection.get('selected_model')}` / `{selection.get('selected_input_config')}`"
    )
    a("")
    a("**E. Difficult bearings:** those with highest median MAE in per-bearing analysis above.")
    a("")
    a("**F. Early/mid/late:** see early_MAE / mid_MAE / late_MAE columns; late-life often hardest or most critical.")
    a("")
    a(
        "**G. Accurate enough for maintenance decisions?** Not as a standalone certainty source. "
        "Errors of thousands of seconds on multi-hour lives imply the decision layer needs "
        "conservative thresholds and uncertainty handling."
    )
    a("")
    a(
        "**H. Remaining uncertainty:** small n, operating-condition confounding, feature noise, "
        "no external Test_set validation, limited tuning, HI fold variability."
    )
    a("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _part_key(model_name: str, input_config: str, fold_id: int) -> str:
    return f"fold{fold_id}__{input_config}__{model_name}"


def _save_part(key: str, pred_df: pd.DataFrame, row: dict[str, Any]) -> None:
    PRED_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(PRED_PARTS_DIR / f"{key}.csv", index=False)
    (METRICS_PARTS_DIR / f"{key}.json").write_text(
        json.dumps(row, indent=2, default=str), encoding="utf-8"
    )


def _part_done(key: str) -> bool:
    return (PRED_PARTS_DIR / f"{key}.csv").is_file() and (
        METRICS_PARTS_DIR / f"{key}.json"
    ).is_file()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ["baseline", "random_forest", "hist_gradient_boosting", "lstm"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PARTS_DIR.mkdir(parents=True, exist_ok=True)

    print("STEP 6 — LOBO RUL modeling (Learning_set only)", flush=True)
    df = load_base_dataframe()
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)

    input_configs = ["features", "hi_b", "features_hi_b"]
    tabular_models = [
        "mean_rul_baseline",
        "linear_elapsed_baseline",
        "random_forest",
        "hist_gradient_boosting",
    ]

    leakage = {"lobo_folds": len(folds), "held_out_never_in_train": True}

    for fold in folds:
        print(f"\n=== Fold {fold.fold_id}: hold out {fold.held_out_bearing} ===", flush=True)
        assert fold.held_out_bearing not in fold.train_bearings
        for input_config in input_configs:
            print(f"  prepare {input_config} ...", flush=True)
            train_x, test_x, feat_cols, prep = prepare_fold_frames(
                df, fold.train_bearings, fold.held_out_bearing, input_config
            )
            assert fold.held_out_bearing not in prep.get("scaler_train_bearings", [])

            for model_name in tabular_models:
                key = _part_key(model_name, input_config, fold.fold_id)
                if _part_done(key):
                    print(f"  skip existing {model_name} / {input_config}", flush=True)
                    continue
                print(f"  {model_name} / {input_config} ...", flush=True)
                pred_df, row = run_tabular_model_fold(
                    model_name,
                    input_config,
                    fold.fold_id,
                    fold.train_bearings,
                    fold.held_out_bearing,
                    train_x,
                    test_x,
                    feat_cols,
                    prep,
                )
                _save_part(key, pred_df, row)
                sub = "baseline" if "baseline" in model_name else model_name
                art = OUT_DIR / sub / f"fold{fold.fold_id}_{input_config}_{model_name}.json"
                art.write_text(json.dumps(row, indent=2, default=str), encoding="utf-8")

            for window in LSTM_WINDOWS:
                model_name = f"lstm_w{window}"
                key = _part_key(model_name, input_config, fold.fold_id)
                if _part_done(key):
                    print(f"  skip existing {model_name} / {input_config}", flush=True)
                    continue
                print(f"  {model_name} / {input_config} ...", flush=True)
                pred_df, row = run_lstm_fold(
                    input_config,
                    fold.fold_id,
                    fold.train_bearings,
                    fold.held_out_bearing,
                    train_x,
                    test_x,
                    feat_cols,
                    prep,
                    window=window,
                )
                _save_part(key, pred_df, row)
                art = OUT_DIR / "lstm" / f"fold{fold.fold_id}_{input_config}_{model_name}.json"
                art.write_text(json.dumps(row, indent=2, default=str), encoding="utf-8")

    # Assemble
    pred_files = sorted(PRED_PARTS_DIR.glob("*.csv"))
    metric_files = sorted(METRICS_PARTS_DIR.glob("*.json"))
    all_preds = [pd.read_csv(p) for p in pred_files]
    all_metrics = [json.loads(p.read_text(encoding="utf-8")) for p in metric_files]
    pred_all = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    metrics_df = pd.DataFrame(all_metrics)
    pred_all.to_csv(OUT_DIR / "all_predictions.csv", index=False)
    metrics_df.to_csv(OUT_DIR / "model_metrics.csv", index=False)
    summary = summarize_metrics(metrics_df)
    summary.to_csv(OUT_DIR / "model_summary.csv", index=False)

    selection = select_model(summary, metrics_df)
    (OUT_DIR / "model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    print("\nGenerating plots...", flush=True)
    generate_plots(pred_all, metrics_df, selection)

    print("Writing report...", flush=True)
    write_report(metrics_df, summary, selection, leakage)

    print("\n=== SUMMARY (sorted by MAE_median) ===", flush=True)
    if not summary.empty and "MAE_median" in summary.columns:
        print(
            summary.sort_values("MAE_median")[
                [c for c in ["model", "input_config", "MAE_median", "RMSE_median", "PHM_score_median", "late_MAE_median"] if c in summary.columns]
            ].to_string(index=False),
            flush=True,
        )
    print("\nSelected:", selection.get("selected_model"), selection.get("selected_input_config"), flush=True)
    print("STEP 6 complete — no maintenance optimization, no Test_set.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
