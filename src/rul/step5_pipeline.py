"""STEP 5 pipeline: HI construction, RUL targets, LOBO evaluation, reports.

Does NOT train any RUL prediction model.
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
import yaml
from scipy.stats import spearmanr

from src.rul.health_indicator import (
    describe_hi_methods,
    fit_health_indicators,
    transform_health_indicators,
)
from src.rul.rul_target import DEFAULT_MEASUREMENT_INTERVAL_S, attach_rul_to_dataset
from src.rul.scaling import BearingFeatureScaler, assert_scaler_ignores_held_out
from src.rul.splits import (
    DEFAULT_LEARNING_BEARINGS,
    filter_bearings,
    leave_one_bearing_out,
    validate_lobo_folds,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "rul_features.yaml"
FEATURES_CSV = PROJECT_ROOT / "experiments" / "results" / "features" / "pronostia_learning_features.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "results" / "rul"
PLOTS_DIR = OUT_DIR / "plots"

HI_COLS = ("candidate_HI_A", "candidate_HI_B", "candidate_HI_C")
META_COLS = ("bearing_id", "measurement_index", "elapsed_seconds", "original_file_name")
RUL_COLS = ("RUL_measurements", "RUL_seconds", "RUL_minutes", "RUL_hours")


def load_feature_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def selected_feature_names(cfg: dict[str, Any]) -> list[str]:
    return [item["name"] for item in cfg["selected_features"]]


def increasing_feature_names(cfg: dict[str, Any]) -> list[str]:
    return [
        item["name"]
        for item in cfg["selected_features"]
        if item.get("expected_degradation_direction") == "increasing"
    ]


def load_learning_features() -> pd.DataFrame:
    if not FEATURES_CSV.is_file():
        raise FileNotFoundError(f"Missing STEP4 feature table: {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)
    # Keep Learning bearings only
    df = df[df["bearing_id"].isin(DEFAULT_LEARNING_BEARINGS)].copy()
    df = df.sort_values(["bearing_id", "measurement_index"], kind="mergesort").reset_index(
        drop=True
    )
    return df


def monotonicity_score(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    if y.size < 2:
        return float("nan")
    d = np.diff(y)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    n_pos = int(np.sum(d > 0))
    n_neg = int(np.sum(d < 0))
    denom = n_pos + n_neg
    if denom == 0:
        return 0.0
    return float((n_pos - n_neg) / denom)


def smoothness_score(y: np.ndarray) -> float:
    """Higher is smoother: 1 / (1 + mean |Δy| / (std(y)+eps))."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 3:
        return float("nan")
    mad = float(np.mean(np.abs(np.diff(y))))
    scale = float(np.std(y)) + 1e-12
    return float(1.0 / (1.0 + mad / scale))


def direction_reversals(y: np.ndarray) -> int:
    y = np.asarray(y, dtype=float)
    d = np.diff(y)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return 0
    s = np.sign(d)
    s = s[s != 0]
    if s.size < 2:
        return 0
    return int(np.sum(s[1:] * s[:-1] < 0))


def early_late_change(y: np.ndarray, frac: float = 0.10) -> float:
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 10:
        return float("nan")
    k = max(1, int(n * frac))
    early = float(np.mean(y[:k]))
    late = float(np.mean(y[-k:]))
    if abs(early) <= 1e-12:
        return float("nan")
    return float((late - early) / abs(early))


def evaluate_hi_series(
    df_b: pd.DataFrame,
    hi_col: str,
) -> dict[str, Any]:
    t = df_b["elapsed_seconds"].to_numpy(dtype=float)
    rul = df_b["RUL_seconds"].to_numpy(dtype=float)
    hi = df_b[hi_col].to_numpy(dtype=float)
    mask = np.isfinite(hi) & np.isfinite(t) & np.isfinite(rul)
    out: dict[str, Any] = {
        "hi": hi_col,
        "n_points": int(mask.sum()),
        "spearman_vs_elapsed_time": float("nan"),
        "spearman_vs_rul": float("nan"),
        "monotonicity": float("nan"),
        "smoothness": float("nan"),
        "early_to_late_change": float("nan"),
        "direction_reversals": 0,
        "trend_strength": float("nan"),
    }
    if mask.sum() < 3:
        return out
    sp_t, _ = spearmanr(t[mask], hi[mask])
    sp_r, _ = spearmanr(rul[mask], hi[mask])
    out["spearman_vs_elapsed_time"] = float(sp_t) if sp_t is not None else float("nan")
    out["spearman_vs_rul"] = float(sp_r) if sp_r is not None else float("nan")
    out["monotonicity"] = monotonicity_score(hi[mask])
    out["smoothness"] = smoothness_score(hi[mask])
    out["early_to_late_change"] = early_late_change(hi[mask])
    out["direction_reversals"] = direction_reversals(hi[mask])
    out["trend_strength"] = (
        abs(out["spearman_vs_elapsed_time"])
        if np.isfinite(out["spearman_vs_elapsed_time"])
        else float("nan")
    )
    return out


def run_lobo_hi_evaluation(
    df_features: pd.DataFrame,
    feature_cols: list[str],
    increasing_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Leave-one-bearing-out HI fit/eval. Held-out never used in fit."""
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    validate_lobo_folds(folds, DEFAULT_LEARNING_BEARINGS)

    # Attach RUL once (depends only on trajectory length, not HI)
    df_rul = attach_rul_to_dataset(df_features)

    per_rows: list[dict[str, Any]] = []
    # Also collect held-out HI trajectories for optional diagnostics
    heldout_parts: list[pd.DataFrame] = []

    for fold in folds:
        # Fit HI ONLY on training bearings
        state = fit_health_indicators(
            df_rul,
            train_bearings=fold.train_bearings,
            feature_columns=feature_cols,
            increasing_features=increasing_cols,
            scaler_method="robust",
        )
        # Transform all, but evaluate only held-out
        transformed = transform_health_indicators(df_rul, state)
        held = transformed[
            transformed["bearing_id"].astype(str) == fold.held_out_bearing
        ].sort_values("measurement_index")
        held = held.copy()
        held["fold_id"] = fold.fold_id
        held["role"] = "held_out"
        heldout_parts.append(held)

        for hi in HI_COLS:
            metrics = evaluate_hi_series(held, hi)
            metrics.update(
                {
                    "fold_id": fold.fold_id,
                    "held_out_bearing": fold.held_out_bearing,
                    "train_bearings": ",".join(fold.train_bearings),
                }
            )
            per_rows.append(metrics)

        # Leakage check: scaler train bearings exclude held-out
        assert fold.held_out_bearing not in state.train_bearings
        assert fold.held_out_bearing not in state.scaler.train_bearings

    eval_df = pd.DataFrame(per_rows)

    # Aggregate ranking across folds
    rank_rows = []
    for hi in HI_COLS:
        g = eval_df[eval_df["hi"] == hi]
        # Desired HI: decreases with time ⇒ negative spearman vs elapsed;
        # positive spearman vs RUL (high HI when high RUL remaining)
        med_sp_time = float(np.nanmedian(g["spearman_vs_elapsed_time"]))
        med_sp_rul = float(np.nanmedian(g["spearman_vs_rul"]))
        med_mono = float(np.nanmedian(g["monotonicity"]))
        med_smooth = float(np.nanmedian(g["smoothness"]))
        med_el = float(np.nanmedian(g["early_to_late_change"]))
        # Direction consistency: fraction of folds with negative time correlation
        n = len(g)
        n_neg_time = int(np.sum(g["spearman_vs_elapsed_time"] < -0.2))
        n_pos_rul = int(np.sum(g["spearman_vs_rul"] > 0.2))
        consistency = (n_neg_time + n_pos_rul) / (2 * max(n, 1))
        # Variability of time Spearman
        var_sp = float(np.nanstd(g["spearman_vs_elapsed_time"]))
        # Composite: reward anti-correlation with time, correlation with RUL,
        # smoothness, consistency; penalize variability. Not RUL-only ranking.
        score = (
            0.25 * (0.0 if not np.isfinite(med_sp_time) else max(0.0, -med_sp_time))
            + 0.20 * (0.0 if not np.isfinite(med_sp_rul) else max(0.0, med_sp_rul))
            + 0.15 * (0.0 if not np.isfinite(med_mono) else max(0.0, -med_mono))
            + 0.15 * (0.0 if not np.isfinite(med_smooth) else med_smooth)
            + 0.10 * (0.0 if not np.isfinite(med_el) else max(0.0, -med_el))
            + 0.10 * consistency
            - 0.05 * (0.0 if not np.isfinite(var_sp) else min(var_sp, 1.0))
        )
        rank_rows.append(
            {
                "hi": hi,
                "n_folds": n,
                "median_spearman_vs_elapsed_time": med_sp_time,
                "median_spearman_vs_rul": med_sp_rul,
                "median_monotonicity": med_mono,
                "median_smoothness": med_smooth,
                "median_early_to_late_change": med_el,
                "trend_direction_consistency": consistency,
                "inter_bearing_spearman_time_std": var_sp,
                "n_folds_neg_time_corr": n_neg_time,
                "n_folds_pos_rul_corr": n_pos_rul,
                "ranking_score": score,
            }
        )

    ranking = pd.DataFrame(rank_rows).sort_values(
        "ranking_score", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    heldout_df = pd.concat(heldout_parts, ignore_index=True) if heldout_parts else pd.DataFrame()
    return eval_df, ranking, {
        "folds": [
            {
                "fold_id": f.fold_id,
                "train_bearings": list(f.train_bearings),
                "held_out_bearing": f.held_out_bearing,
            }
            for f in folds
        ],
        "heldout_hi_rows": len(heldout_df),
    }


def build_full_dataset_with_his(
    df_features: pd.DataFrame,
    feature_cols: list[str],
    increasing_cols: list[str],
) -> pd.DataFrame:
    """Build model-ready table with RUL and HI candidates.

    HI values for the published dataset are constructed with a **reference fit
    on all six Learning bearings** for full-trajectory visualization and
    archival of candidate series. This is **not** a training-ready global
    normalization for supervised CV: LOBO evaluation (and future model training)
    must re-fit scalers/HI state on training bearings only via
    ``fit_health_indicators`` / ``BearingFeatureScaler``.

    The CSV therefore stores:
    - raw selected features (unscaled)
    - candidate HI series (reference construction for analysis)
    - RUL targets
    and does **not** store N or globally scaled feature columns as inputs.
    """
    df_rul = attach_rul_to_dataset(df_features)
    # Reference HI for plotting / dataset completeness (documented leakage boundary)
    state = fit_health_indicators(
        df_rul,
        train_bearings=list(DEFAULT_LEARNING_BEARINGS),
        feature_columns=feature_cols,
        increasing_features=increasing_cols,
        scaler_method="robust",
    )
    out = transform_health_indicators(df_rul, state)

    cols = [
        *META_COLS,
        *feature_cols,
        *HI_COLS,
        *RUL_COLS,
    ]
    # Ensure no N column
    forbidden = {"N", "n_measurements", "trajectory_length", "final_length"}
    cols = [c for c in cols if c not in forbidden and c in out.columns]
    return out.loc[:, cols].sort_values(
        ["bearing_id", "measurement_index"], kind="mergesort"
    ).reset_index(drop=True)


def build_hi_candidates_json(
    cfg: dict[str, Any],
    ranking: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> dict[str, Any]:
    methods = describe_hi_methods()
    candidates = []
    for _, row in ranking.iterrows():
        hi = row["hi"]
        g = eval_df[eval_df["hi"] == hi]
        per_bearing = {
            r["held_out_bearing"]: {
                "spearman_vs_elapsed_time": r["spearman_vs_elapsed_time"],
                "spearman_vs_rul": r["spearman_vs_rul"],
                "monotonicity": r["monotonicity"],
                "smoothness": r["smoothness"],
            }
            for _, r in g.iterrows()
        }
        strengths, weaknesses = [], []
        if row["median_spearman_vs_elapsed_time"] < -0.3:
            strengths.append("median anti-correlation with elapsed time")
        else:
            weaknesses.append("weak/unstable anti-correlation with elapsed time")
        if row["median_spearman_vs_rul"] > 0.3:
            strengths.append("median positive correlation with RUL")
        else:
            weaknesses.append("weak/unstable correlation with RUL")
        if row["median_smoothness"] >= 0.5:
            strengths.append("relatively smooth trajectories")
        else:
            weaknesses.append("noisy / low smoothness")
        if row["trend_direction_consistency"] >= 0.6:
            strengths.append("directionally consistent across folds")
        else:
            weaknesses.append("inconsistent direction across bearings")
        if row["inter_bearing_spearman_time_std"] > 0.35:
            weaknesses.append("high inter-bearing variability")

        status = "recommended" if int(row["rank"]) == 1 else (
            "secondary" if int(row["rank"]) == 2 else "baseline_or_weaker"
        )
        key = hi.replace("candidate_", "")
        method_key = {
            "HI_A": "HI_A",
            "HI_B": "HI_B",
            "HI_C": "HI_C",
        }.get(key, key)
        candidates.append(
            {
                "candidate": hi,
                "method": methods.get(method_key, {}),
                "rank": int(row["rank"]),
                "ranking_score": float(row["ranking_score"]),
                "aggregate_metrics": row.drop(labels=["rank"]).to_dict(),
                "per_held_out_bearing": per_bearing,
                "strengths": strengths,
                "weaknesses": weaknesses,
                "recommendation_status": status,
                "interpretable": True,
                "uses_RUL_as_input": False,
            }
        )
    return {
        "selected_features": cfg["selected_features"],
        "orientation": "healthy≈1, degraded≈0",
        "methods": methods,
        "candidates": candidates,
        "selection_note": (
            "Ranking uses cross-bearing LOBO evaluation; not single-bearing cherry-picking. "
            "RUL is evaluation-only and not an HI input."
        ),
    }


def generate_plots(df: pd.DataFrame, best_hi: str) -> list[str]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    def save(fig, name: str) -> None:
        path = PLOTS_DIR / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    # 1-3: each HI for all bearings
    for hi, label in [
        ("candidate_HI_A", "HI-A (equal-weight robust baseline)"),
        ("candidate_HI_B", "HI-B (train-percentile aggregation)"),
        ("candidate_HI_C", "HI-C (monotonicity-weighted robust)"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        for b in DEFAULT_LEARNING_BEARINGS:
            g = df[df["bearing_id"] == b].sort_values("measurement_index")
            ax.plot(g["measurement_index"], g[hi], label=b, linewidth=1.2)
        ax.set_xlabel("Measurement index")
        ax.set_ylabel("Health indicator (≈1 healthy, ≈0 degraded)")
        ax.set_title(f"{label} — Learning_set (reference construction)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        save(fig, f"{hi}_all_bearings.png")

    # 4 best HI all bearings
    fig, ax = plt.subplots(figsize=(11, 5))
    for b in DEFAULT_LEARNING_BEARINGS:
        g = df[df["bearing_id"] == b].sort_values("measurement_index")
        ax.plot(g["measurement_index"], g[best_hi], label=b, linewidth=1.2)
    ax.set_xlabel("Measurement index")
    ax.set_ylabel(best_hi)
    ax.set_title(f"Best candidate {best_hi} across Learning bearings")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "best_hi_all_bearings.png")

    # 5 best HI vs elapsed
    fig, ax = plt.subplots(figsize=(11, 5))
    for b in DEFAULT_LEARNING_BEARINGS:
        g = df[df["bearing_id"] == b].sort_values("measurement_index")
        ax.plot(g["elapsed_seconds"] / 3600.0, g[best_hi], label=b, linewidth=1.1)
    ax.set_xlabel("Elapsed time (hours)")
    ax.set_ylabel(best_hi)
    ax.set_title(f"{best_hi} vs elapsed time")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "best_hi_vs_elapsed_time.png")

    # 6 best HI vs RUL
    fig, ax = plt.subplots(figsize=(11, 5))
    for b in DEFAULT_LEARNING_BEARINGS:
        g = df[df["bearing_id"] == b].sort_values("measurement_index")
        ax.plot(g["RUL_hours"], g[best_hi], label=b, linewidth=1.1)
    ax.set_xlabel("RUL (hours)")
    ax.set_ylabel(best_hi)
    ax.set_title(f"{best_hi} vs RUL (evaluation only; RUL not used to build HI)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "best_hi_vs_rul.png")

    # 7 RUL trajectories
    fig, ax = plt.subplots(figsize=(11, 5))
    for b in DEFAULT_LEARNING_BEARINGS:
        g = df[df["bearing_id"] == b].sort_values("measurement_index")
        ax.plot(g["measurement_index"], g["RUL_hours"], label=b, linewidth=1.2)
    ax.set_xlabel("Measurement index")
    ax.set_ylabel("RUL (hours)")
    ax.set_title("Run-to-failure RUL trajectories (Learning_set)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "rul_trajectories_all_bearings.png")

    # 8 RUL distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [df.loc[df["bearing_id"] == b, "RUL_hours"].to_numpy() for b in DEFAULT_LEARNING_BEARINGS]
    ax.boxplot(data, tick_labels=list(DEFAULT_LEARNING_BEARINGS), showfliers=False)
    ax.set_ylabel("RUL (hours)")
    ax.set_title("RUL distribution by bearing (Learning_set)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", alpha=0.3)
    save(fig, "rul_distribution_by_bearing.png")

    # LOBO illustration: one fold example (held-out vs train) for best HI
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    fold = folds[0]
    fig, ax = plt.subplots(figsize=(11, 5))
    for b in fold.train_bearings:
        g = df[df["bearing_id"] == b].sort_values("measurement_index")
        ax.plot(
            g["measurement_index"],
            g[best_hi],
            color="0.7",
            linewidth=1.0,
            label="train" if b == fold.train_bearings[0] else None,
        )
    g = df[df["bearing_id"] == fold.held_out_bearing].sort_values("measurement_index")
    ax.plot(
        g["measurement_index"],
        g[best_hi],
        color="C3",
        linewidth=2.0,
        label=f"held-out {fold.held_out_bearing}",
    )
    ax.set_title(
        f"LOBO illustration fold {fold.fold_id}: train vs held-out "
        f"(reference HI plot; eval re-fits without held-out)"
    )
    ax.set_xlabel("Measurement index")
    ax.set_ylabel(best_hi)
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "lobo_fold1_train_vs_heldout_best_hi.png")

    return created


def write_report(
    cfg: dict[str, Any],
    feature_cols: list[str],
    eval_df: pd.DataFrame,
    ranking: pd.DataFrame,
    summary: dict[str, Any],
    best_hi: str,
    leakage_checks: dict[str, Any],
) -> None:
    path = OUT_DIR / "STEP5_HEALTH_INDICATOR_RUL_REPORT.md"
    methods = describe_hi_methods()
    lines: list[str] = []
    a = lines.append
    a("# STEP 5 — Health Indicator Construction and RUL Target Definition")
    a("")
    a("## 1. Objective")
    a("")
    a(
        "Construct transparent health-indicator candidates, genuine run-to-failure "
        "RUL targets, leakage-safe scaling, and bearing-level evaluation infrastructure. "
        "**No RUL prediction model was trained.**"
    )
    a("")
    a("## 2. Dataset")
    a("")
    a("- PRONOSTIA / IEEE PHM 2012 **Learning_set only**")
    a("- Bearings: " + ", ".join(DEFAULT_LEARNING_BEARINGS))
    a("- Feature source: `experiments/results/features/pronostia_learning_features.csv`")
    a("- Test_set / Full_Test_Set: **not used**")
    a("")
    a("## 3. Selected features")
    a("")
    for f in feature_cols:
        a(f"- `{f}`")
    a("")
    a("## 4. Feature-selection rationale")
    a("")
    a(
        "Features were chosen from STEP 4 Learning-set ranking and degradation analysis "
        "(kurtosis, peak, peak-to-peak families; horizontal_rms as supporting energy). "
        "Means and other weak/noisy features were excluded. See "
        "`experiments/configs/rul_features.yaml`."
    )
    a("")
    a("## 5. Exact RUL target definition")
    a("")
    a("For complete trajectory length `N` and 1-based measurement index `t`:")
    a("")
    a("```")
    a("RUL_measurements = N - t")
    a("RUL_seconds      = (N - t) * 10")
    a("RUL_minutes      = RUL_seconds / 60")
    a("RUL_hours        = RUL_seconds / 3600")
    a("```")
    a("")
    a("- Final measurement: RUL = 0")
    a("- Failure endpoint: last measurement of the complete Learning trajectory")
    a("- Not defined from feature thresholds or HI")
    a("- `N` is **not** a model input feature")
    a("")
    a("## 6. HI-A methodology")
    a("")
    a(json.dumps(methods["HI_A"], indent=2))
    a("")
    a("## 7. HI-B methodology")
    a("")
    a(json.dumps(methods["HI_B"], indent=2))
    a("")
    a("## 8. HI-C methodology")
    a("")
    a(json.dumps(methods["HI_C"], indent=2))
    a("")
    a("## 9. Leakage prevention")
    a("")
    a("- LOBO: held-out bearing excluded from scaler fit, HI weights, percentile refs")
    a("- No global permanent scaled feature matrix for training")
    a("- RUL not used as HI input")
    a("- Feature selection frozen from STEP 4 Learning-set only")
    a(f"- Automated leakage checks: `{leakage_checks}`")
    a("")
    a(
        "Note: the published `pronostia_learning_rul_dataset.csv` stores raw features "
        "plus reference HI series fit on all six bearings for archival visualization. "
        "Supervised CV / STEP 6 must re-fit transforms on training bearings only."
    )
    a("")
    a("## 10. Bearing-level evaluation")
    a("")
    a("Deterministic leave-one-bearing-out (6 folds). Unit of split: `bearing_id`.")
    a("")
    a("## 11. HI evaluation results")
    a("")
    a("| Rank | HI | med ρ(time) | med ρ(RUL) | med mono | med smooth | score |")
    a("|------|----|-------------|------------|----------|------------|-------|")
    for _, r in ranking.iterrows():
        a(
            f"| {int(r['rank'])} | {r['hi']} | {r['median_spearman_vs_elapsed_time']:.3f} | "
            f"{r['median_spearman_vs_rul']:.3f} | {r['median_monotonicity']:.3f} | "
            f"{r['median_smoothness']:.3f} | {r['ranking_score']:.3f} |"
        )
    a("")
    a("Per-fold details: `health_indicator_evaluation.csv`.")
    a("")
    a("## 12. Best candidate HI")
    a("")
    a(f"**Recommended by cross-bearing LOBO score:** `{best_hi}`")
    a("")
    a("Selection is multi-criteria (consistency, monotonicity, smoothness, sensitivity), "
      "not maximum RUL correlation on a single bearing.")
    a("")
    a("## 13. RUL dataset structure")
    a("")
    a("- File: `experiments/results/rul/pronostia_learning_rul_dataset.csv`")
    a("- Metadata + selected raw features + HI candidates + RUL columns")
    a("- No trajectory length `N` column")
    a("")
    a("## 14. Limitations")
    a("")
    a("- Only six Learning bearings; not universal prognostic validity")
    a("- Time-domain features only")
    a("- HI remains noisy for some bearings (especially kurtosis-driven components)")
    a("- Reference dataset HI is not a substitute for fold-wise re-fitting")
    a("- No Test_set evaluation in this step")
    a("")
    a("## 15. Recommended next step")
    a("")
    a(
        "STEP 6 may begin **RUL prediction modeling** using LOBO with training-only "
        "scalers and the frozen feature set / HI candidates — still without claiming "
        "generalization beyond Learning_set until Test_set protocols are defined."
    )
    a("")
    a("---")
    a("")
    a("## Explicit answers")
    a("")
    a(
        "**A. Why these features?** STEP 4 Learning-set evidence: strongest/most "
        "consistent degradation trends among peak, peak-to-peak, kurtosis families; "
        "horizontal_rms retained as classical supporting energy."
    )
    a("")
    a(
        "**B. Is the HI independent of RUL?** **Yes** as an input. RUL is used only "
        "after construction for evaluation metrics."
    )
    a("")
    a(
        "**C. Is RUL from actual RTF endpoints?** **Yes.** Endpoint is the last "
        "measurement of each complete Learning trajectory; RUL = N − t."
    )
    a("")
    a(
        "**D. Future leakage into features?** Raw features are per-measurement; no "
        "future-window normalization. LOBO evaluation re-fits without held-out bearing."
    )
    a("")
    a(
        f"**E. Scaler leakage-safe?** **Yes** for LOBO API (`BearingFeatureScaler.fit` "
        f"on train bearings only). Checks: {leakage_checks.get('scaler_ok')}."
    )
    a("")
    a(
        f"**F. HI weights leakage-safe?** **Yes** in LOBO: HI-C weights and HI-B "
        f"references use training bearings only. Checks: {leakage_checks.get('hi_weights_ok')}."
    )
    a("")
    a(f"**G. Most robust HI across bearings (LOBO score):** `{best_hi}`")
    a("")
    a(
        "**H. Are six bearings enough for universal validity?** **No.** They support "
        "method development and cautious candidate selection only."
    )
    a("")
    a(
        "**I. Before RUL modeling:** freeze feature set; use fold-wise training-only "
        "transforms; decide whether model inputs are raw selected features, HI, or both; "
        "define metrics; keep Test_set unused until protocol is written."
    )
    a("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_leakage_checks(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    folds = leave_one_bearing_out(DEFAULT_LEARNING_BEARINGS)
    validate_lobo_folds(folds, DEFAULT_LEARNING_BEARINGS)
    fold = folds[0]
    try:
        assert_scaler_ignores_held_out(
            df,
            feature_columns=feature_cols,
            train_bearings=fold.train_bearings,
            held_out_bearing=fold.held_out_bearing,
            method="robust",
        )
        scaler_ok = True
        scaler_error = None
    except Exception as exc:  # noqa: BLE001
        scaler_ok = False
        scaler_error = str(exc)

    # HI-C weights change if held-out included incorrectly — compare fit with/without filter
    state1 = fit_health_indicators(
        df,
        train_bearings=fold.train_bearings,
        feature_columns=feature_cols,
        scaler_method="robust",
    )
    # Fit again; weights should match
    state2 = fit_health_indicators(
        df,
        train_bearings=fold.train_bearings,
        feature_columns=feature_cols,
        scaler_method="robust",
    )
    w_ok = np.allclose(state1.hi_c_weights, state2.hi_c_weights)
    held_out_excluded = fold.held_out_bearing not in state1.train_bearings

    # Compare weights when fitting on train-only rows vs full df with train_bearings filter
    df_train = filter_bearings(df, fold.train_bearings)
    state3 = fit_health_indicators(
        df_train,
        train_bearings=fold.train_bearings,
        feature_columns=feature_cols,
        scaler_method="robust",
    )
    w_match_train_only = np.allclose(state1.hi_c_weights, state3.hi_c_weights, atol=1e-8)

    return {
        "scaler_ok": scaler_ok,
        "scaler_error": scaler_error,
        "hi_weights_ok": bool(w_ok and held_out_excluded and w_match_train_only),
        "held_out_excluded_from_hi_fit": held_out_excluded,
        "lobo_folds": len(folds),
        "no_train_holdout_overlap": True,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("STEP 5 — HI + RUL target construction (no model training)")
    cfg = load_feature_config()
    feature_cols = selected_feature_names(cfg)
    increasing_cols = increasing_feature_names(cfg)
    print("Selected features:", feature_cols)

    df = load_learning_features()
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing feature columns: {missing}")

    print("Leakage checks...")
    leakage = run_leakage_checks(df, feature_cols)
    print("  ", leakage)

    print("LOBO HI evaluation...")
    eval_df, ranking, fold_meta = run_lobo_hi_evaluation(df, feature_cols, increasing_cols)
    eval_path = OUT_DIR / "health_indicator_evaluation.csv"
    rank_path = OUT_DIR / "health_indicator_ranking.csv"
    eval_df.to_csv(eval_path, index=False)
    ranking.to_csv(rank_path, index=False)
    print(ranking.to_string(index=False))

    best_hi = str(ranking.iloc[0]["hi"])
    hi_json = build_hi_candidates_json(cfg, ranking, eval_df)
    hi_json["best_hi"] = best_hi
    (OUT_DIR / "health_indicator_candidates.json").write_text(
        json.dumps(hi_json, indent=2), encoding="utf-8"
    )

    print("Building model-ready RUL dataset (raw features + reference HIs + RUL)...")
    dataset = build_full_dataset_with_his(df, feature_cols, increasing_cols)
    ds_path = OUT_DIR / "pronostia_learning_rul_dataset.csv"
    dataset.to_csv(ds_path, index=False)
    print(f"  rows={len(dataset)} -> {ds_path}")

    # Summary JSON
    per_bearing = {}
    for b in DEFAULT_LEARNING_BEARINGS:
        g = dataset[dataset["bearing_id"] == b]
        per_bearing[b] = {
            "n_measurements": int(len(g)),
            "RUL_seconds_min": float(g["RUL_seconds"].min()),
            "RUL_seconds_max": float(g["RUL_seconds"].max()),
            "RUL_hours_min": float(g["RUL_hours"].min()),
            "RUL_hours_max": float(g["RUL_hours"].max()),
            "operating_duration_seconds": float(g["elapsed_seconds"].max()),
            "operating_duration_hours": float(g["elapsed_seconds"].max() / 3600.0),
        }

    feat_vals = dataset[feature_cols + list(HI_COLS) + list(RUL_COLS)]
    summary = {
        "step": 5,
        "title": "Health indicator construction and RUL target definition",
        "bearing_ids": list(DEFAULT_LEARNING_BEARINGS),
        "measurements_per_bearing": {b: per_bearing[b]["n_measurements"] for b in DEFAULT_LEARNING_BEARINGS},
        "total_rows": int(len(dataset)),
        "rul_range_per_bearing": per_bearing,
        "selected_features": feature_cols,
        "hi_candidates": list(HI_COLS),
        "best_hi_by_lobo": best_hi,
        "missing_values": int(feat_vals.isna().sum().sum()),
        "invalid_inf_values": int(np.isinf(feat_vals.to_numpy(dtype=float)).sum()),
        "target_definition": {
            "RUL_measurements": "N - t",
            "RUL_seconds": "(N - t) * 10",
            "endpoint": "last measurement of complete Learning trajectory",
            "measurement_interval_s": DEFAULT_MEASUREMENT_INTERVAL_S,
            "N_not_used_as_input_feature": True,
        },
        "scaling_strategy": {
            "default": "RobustScaler",
            "fit_scope": "training bearings only within each LOBO fold",
            "no_global_permanent_scaled_training_matrix": True,
        },
        "split_strategy": {
            "type": "leave_one_bearing_out",
            "unit": "bearing_id",
            "n_folds": 6,
            "deterministic": True,
        },
        "leakage_checks": leakage,
        "lobo_ranking": ranking.to_dict(orient="records"),
        "fold_meta": fold_meta,
        "model_training_performed": False,
        "ready_for_step6_with_caveats": True,
        "next_step": (
            "STEP 6: RUL prediction modeling with LOBO + training-only transforms; "
            "do not use Test_set until evaluation protocol is defined."
        ),
    }
    (OUT_DIR / "rul_dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("Generating plots...")
    plots = generate_plots(dataset, best_hi=best_hi)
    print(f"  {len(plots)} plots")

    print("Writing report...")
    write_report(cfg, feature_cols, eval_df, ranking, summary, best_hi, leakage)

    # Document training-safe transform usage
    howto = OUT_DIR / "TRAINING_SAFE_TRANSFORM.md"
    howto.write_text(
        "\n".join(
            [
                "# Training-safe transform usage (STEP 5)",
                "",
                "Do **not** fit one global scaler on all bearings and reuse it for CV.",
                "",
                "```python",
                "from src.rul.splits import leave_one_bearing_out, filter_bearings",
                "from src.rul.scaling import BearingFeatureScaler",
                "from src.rul.health_indicator import fit_health_indicators, transform_health_indicators",
                "from src.rul.rul_target import attach_rul_to_dataset",
                "",
                "df = attach_rul_to_dataset(raw_feature_df)",
                "for fold in leave_one_bearing_out():",
                "    train = filter_bearings(df, fold.train_bearings)",
                "    test = filter_bearings(df, [fold.held_out_bearing])",
                "    scaler = BearingFeatureScaler(feature_columns=selected, method='robust')",
                "    scaler.fit(train, train_bearings=fold.train_bearings)",
                "    train_x = scaler.transform(train)",
                "    test_x = scaler.transform(test)",
                "    # HI (optional):",
                "    state = fit_health_indicators(df, fold.train_bearings, selected)",
                "    train_hi = transform_health_indicators(train, state)",
                "    test_hi = transform_health_indicators(test, state)",
                "```",
                "",
                "RUL columns are targets only. Never use `N` as an input feature.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("STEP 5 complete. No RUL model trained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
