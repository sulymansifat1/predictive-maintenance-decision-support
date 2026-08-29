"""STEP 4 exploratory degradation analysis for PRONOSTIA Learning_set features.

Produces plots, quantitative trend metrics, feature ranking, health-indicator
candidates, and written reports. Does not train models or create RUL labels.

Usage (repository root)::

    python -m src.features.step4_degradation_analysis
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.features.extract_pronostia_features import (
    FEATURE_COLUMNS,
    LEARNING_BEARINGS,
    FEATURES_CSV,
    MEASUREMENT_INTERVAL_S,
    OUTPUT_DIR,
    QUALITY_JSON,
    SAMPLING_FREQUENCY_HZ,
    SAMPLES_PER_FILE,
    run_extraction,
)
from src.features.vibration_features import FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLOTS_RAW = OUTPUT_DIR / "plots" / "raw"
PLOTS_SMOOTHED = OUTPUT_DIR / "plots" / "smoothed"
ANALYSIS_CSV = OUTPUT_DIR / "feature_analysis.csv"
RANKING_CSV = OUTPUT_DIR / "feature_ranking.csv"
HI_CANDIDATES_JSON = OUTPUT_DIR / "health_indicator_candidates.json"
REPORT_MD = OUTPUT_DIR / "STEP4_DEGRADATION_ANALYSIS.md"
SUMMARY_JSON = OUTPUT_DIR / "step4_summary.json"

# Fixed a priori early/late life fractions (chosen before inspecting results).
EARLY_FRAC = 0.10
LATE_FRAC = 0.10

# Rolling median window for exploratory smoothed plots only.
# Window of 21 measurements ≈ 210 s at 10 s spacing — enough to suppress
# short-term burst noise without erasing multi-hour degradation trends.
SMOOTH_WINDOW = 21
SMOOTH_METHOD = "rolling_median"

# Thresholds for qualitative trend labels (transparent, fixed a priori).
MEANINGFUL_ABS_SPEARMAN = 0.30
HIGH_NOISE_CV = 0.50
STRONG_ABS_SPEARMAN = 0.60

CHANNELS = ("horizontal", "vertical")
TREND_FEATURES = (
    "rms",
    "std",
    "peak",
    "peak_to_peak",
    "kurtosis",
    "crest_factor",
    "mean",
    "min",
    "max",
)


def ensure_features() -> tuple[pd.DataFrame, dict[str, Any]]:
    if FEATURES_CSV.is_file() and QUALITY_JSON.is_file():
        df = pd.read_csv(FEATURES_CSV)
        report = json.loads(QUALITY_JSON.read_text(encoding="utf-8"))
        # regenerate if incomplete
        if set(LEARNING_BEARINGS).issubset(set(df["bearing_id"].unique())):
            return df, report
    return run_extraction()


def rolling_median(series: pd.Series, window: int = SMOOTH_WINDOW) -> pd.Series:
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    return series.rolling(window=w, center=True, min_periods=max(1, w // 2)).median()


def monotonicity_score(y: np.ndarray) -> float:
    """Fraction of consecutive differences that are non-negative, mapped to [-1, 1].

    score = (n_pos - n_neg) / (n_pos + n_neg)
    +1 fully non-decreasing, -1 fully non-increasing, ~0 mixed.
    """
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


def trend_strength(y: np.ndarray, x: np.ndarray) -> float:
    """Absolute Spearman correlation as a simple trend-strength proxy in [0, 1]."""
    mask = np.isfinite(y) & np.isfinite(x)
    if mask.sum() < 3:
        return float("nan")
    rho, _ = spearmanr(x[mask], y[mask])
    if rho is None or not np.isfinite(rho):
        return float("nan")
    return float(abs(rho))


def classify_trend(spearman: float, mono: float, cv: float) -> str:
    if not np.isfinite(spearman):
        return "undefined"
    noisy = np.isfinite(cv) and cv >= HIGH_NOISE_CV and abs(spearman) < STRONG_ABS_SPEARMAN
    if noisy and abs(spearman) < MEANINGFUL_ABS_SPEARMAN:
        return "highly_noisy"
    if abs(spearman) < MEANINGFUL_ABS_SPEARMAN and abs(mono) < 0.15:
        return "non_monotonic"
    if spearman >= MEANINGFUL_ABS_SPEARMAN:
        return "increasing"
    if spearman <= -MEANINGFUL_ABS_SPEARMAN:
        return "decreasing"
    if abs(mono) >= 0.15:
        return "weak_directional"
    return "non_monotonic"


def early_late_stats(y: np.ndarray) -> tuple[float, float, float]:
    """Return early mean, late mean, relative change using fixed fractions."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    k = max(1, int(math.floor(n * EARLY_FRAC)))
    early = float(np.mean(y[:k]))
    late = float(np.mean(y[-k:]))
    if abs(early) <= 1e-12:
        rel = float("nan") if abs(late) <= 1e-12 else float("inf")
    else:
        rel = float((late - early) / abs(early))
    return early, late, rel


def analyze_feature_bearing(df_b: pd.DataFrame, feature_col: str) -> dict[str, Any]:
    x = df_b["measurement_index"].to_numpy(dtype=float)
    y = pd.to_numeric(df_b[feature_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y) & np.isfinite(x)
    n = int(mask.sum())
    missing = int((~np.isfinite(y)).sum())

    spearman = pearson = float("nan")
    if n >= 3:
        sp, _ = spearmanr(x[mask], y[mask])
        pe, _ = pearsonr(x[mask], y[mask])
        spearman = float(sp) if sp is not None else float("nan")
        pearson = float(pe) if pe is not None else float("nan")

    mono = monotonicity_score(y[mask]) if n else float("nan")
    strength = trend_strength(y, x)
    y_valid = y[mask]
    std = float(np.std(y_valid, ddof=0)) if n else float("nan")
    mean = float(np.mean(y_valid)) if n else float("nan")
    cv = float(std / abs(mean)) if n and abs(mean) > 1e-12 else float("nan")
    early, late, rel = early_late_stats(y)
    trend = classify_trend(spearman, mono, cv)

    # late-stage sensitivity: relative change of last 10% vs middle 10%
    late_sens = float("nan")
    if n >= 20:
        k = max(1, n // 10)
        mid_start = n // 2 - k // 2
        mid = y_valid[mid_start : mid_start + k]
        late_seg = y_valid[-k:]
        mid_m = float(np.mean(mid)) if mid.size else float("nan")
        late_m = float(np.mean(late_seg)) if late_seg.size else float("nan")
        if np.isfinite(mid_m) and abs(mid_m) > 1e-12:
            late_sens = float((late_m - mid_m) / abs(mid_m))

    m = re.match(r"^(horizontal|vertical)_(.+)$", feature_col)
    channel = m.group(1) if m else ""
    feature = m.group(2) if m else feature_col

    return {
        "feature": feature,
        "channel": channel,
        "feature_col": feature_col,
        "bearing_id": str(df_b["bearing_id"].iloc[0]),
        "condition_id": int(str(df_b["bearing_id"].iloc[0]).replace("Bearing", "").split("_")[0]),
        "n_points": n,
        "missing_value_count": missing,
        "spearman_vs_index": spearman,
        "pearson_vs_index": pearson,
        "monotonicity": mono,
        "trend_strength": strength,
        "coefficient_of_variation": cv,
        "feature_std": std,
        "feature_mean": mean,
        "early_life_mean": early,
        "late_life_mean": late,
        "relative_change_early_to_late": rel,
        "late_stage_sensitivity": late_sens,
        "trend_class": trend,
        "early_late_frac": EARLY_FRAC,
    }


def run_quantitative_analysis(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    feature_cols = [
        c
        for c in df.columns
        if c.startswith("horizontal_") or c.startswith("vertical_")
    ]
    for bearing_id in LEARNING_BEARINGS:
        df_b = df[df["bearing_id"] == bearing_id].sort_values("measurement_index")
        if df_b.empty:
            continue
        for col in feature_cols:
            records.append(analyze_feature_bearing(df_b, col))
    analysis = pd.DataFrame(records)
    analysis.to_csv(ANALYSIS_CSV, index=False)
    return analysis


def run_feature_ranking(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (feature, channel), g in analysis.groupby(["feature", "channel"], sort=False):
        spearman = g["spearman_vs_index"].to_numpy(dtype=float)
        mono = g["monotonicity"].to_numpy(dtype=float)
        strength = g["trend_strength"].to_numpy(dtype=float)
        cv = g["coefficient_of_variation"].to_numpy(dtype=float)
        late_sens = g["late_stage_sensitivity"].to_numpy(dtype=float)
        rel = g["relative_change_early_to_late"].to_numpy(dtype=float)

        meaningful = g["trend_class"].isin(["increasing", "decreasing"]).sum()
        inc = int((g["trend_class"] == "increasing").sum())
        dec = int((g["trend_class"] == "decreasing").sum())
        noisy = int((g["trend_class"] == "highly_noisy").sum())

        # direction consistency: majority sign of spearman among finite values
        signs = np.sign(spearman[np.isfinite(spearman)])
        if signs.size:
            pos = int(np.sum(signs > 0))
            neg = int(np.sum(signs < 0))
            if pos > neg:
                direction = "mostly_increasing"
                consistency = pos / len(signs)
            elif neg > pos:
                direction = "mostly_decreasing"
                consistency = neg / len(signs)
            else:
                direction = "mixed"
                consistency = 0.5
        else:
            direction = "undefined"
            consistency = float("nan")

        med_sp = float(np.nanmedian(np.abs(spearman)))
        med_signed_sp = float(np.nanmedian(spearman))
        med_mono = float(np.nanmedian(mono))
        med_strength = float(np.nanmedian(strength))
        med_cv = float(np.nanmedian(cv))
        med_late = float(np.nanmedian(np.abs(late_sens)))
        med_rel = float(np.nanmedian(rel))

        # Composite ranking score (transparent linear combination, not a trained model)
        # Emphasize cross-bearing |Spearman|, monotonicity, direction consistency,
        # late-stage sensitivity; penalize noise (CV) and mixed directions.
        score = (
            0.35 * (0.0 if not np.isfinite(med_sp) else med_sp)
            + 0.20 * (0.0 if not np.isfinite(med_mono) else abs(med_mono))
            + 0.15 * (0.0 if not np.isfinite(consistency) else consistency)
            + 0.15 * (0.0 if not np.isfinite(med_late) else min(med_late, 5.0) / 5.0)
            + 0.10 * (meaningful / max(len(g), 1))
            - 0.05 * (0.0 if not np.isfinite(med_cv) else min(med_cv, 5.0) / 5.0)
        )

        rows.append(
            {
                "feature": feature,
                "channel": channel,
                "feature_col": f"{channel}_{feature}",
                "n_bearings": int(len(g)),
                "n_bearings_meaningful_trend": int(meaningful),
                "n_bearings_increasing": inc,
                "n_bearings_decreasing": dec,
                "n_bearings_highly_noisy": noisy,
                "median_abs_spearman": med_sp,
                "median_spearman": med_signed_sp,
                "median_monotonicity": med_mono,
                "median_trend_strength": med_strength,
                "median_cv": med_cv,
                "median_abs_late_stage_sensitivity": med_late,
                "median_relative_change_early_to_late": med_rel,
                "trend_direction_summary": direction,
                "direction_consistency": consistency,
                "ranking_score": score,
            }
        )

    ranking = pd.DataFrame(rows).sort_values(
        "ranking_score", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.to_csv(RANKING_CSV, index=False)
    return ranking


def estimate_degradation_onset(df_b: pd.DataFrame, col: str = "horizontal_rms") -> dict[str, Any]:
    """Transparent onset rule on a chosen feature.

    Rule (fixed a priori):
    1. Compute rolling median (window=SMOOTH_WINDOW).
    2. Baseline = median of first 10% of the smoothed series.
    3. Baseline scale = MAD of first 10% (fallback to std).
    4. Onset = first index where smoothed value exceeds
       baseline + 3 * scale for at least 5 consecutive points.
    If never sustained, report undetermined.
    """
    s = pd.to_numeric(df_b[col], errors="coerce")
    idx = df_b["measurement_index"].to_numpy()
    smooth = rolling_median(s, SMOOTH_WINDOW).to_numpy(dtype=float)
    n = smooth.size
    k = max(5, int(math.floor(n * EARLY_FRAC)))
    baseline_seg = smooth[:k]
    baseline_seg = baseline_seg[np.isfinite(baseline_seg)]
    if baseline_seg.size < 3:
        return {
            "feature_col": col,
            "onset_measurement_index": None,
            "onset_elapsed_seconds": None,
            "rule": "baseline_plus_3scale_sustained",
            "status": "undetermined_insufficient_baseline",
        }
    baseline = float(np.median(baseline_seg))
    mad = float(np.median(np.abs(baseline_seg - baseline)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(baseline_seg, ddof=0))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = abs(baseline) * 0.05 + 1e-6
    thresh = baseline + 3.0 * scale
    # Search only after the baseline window to avoid trivial early false positives.
    search_start = k
    above = np.isfinite(smooth) & (smooth > thresh)
    run = 0
    onset_i = None
    for i in range(search_start, n):
        run = run + 1 if above[i] else 0
        if run >= 5:
            onset_i = i - 4
            break
    if onset_i is None:
        return {
            "feature_col": col,
            "onset_measurement_index": None,
            "onset_elapsed_seconds": None,
            "baseline": baseline,
            "threshold": thresh,
            "rule": "baseline_plus_3scale_sustained_after_baseline_window",
            "status": "undetermined_no_sustained_exceedance",
        }
    frac = float(onset_i / max(n - 1, 1))
    m_idx = int(idx[onset_i])
    # Onsets still extremely early (<15% life) are reported but flagged as low confidence.
    status = "estimated" if frac >= 0.15 else "estimated_low_confidence_early"
    return {
        "feature_col": col,
        "onset_measurement_index": m_idx,
        "onset_elapsed_seconds": float((m_idx - 1) * MEASUREMENT_INTERVAL_S),
        "onset_fraction_of_life": frac,
        "baseline": baseline,
        "threshold": thresh,
        "rule": "rolling_median_then_baseline_plus_3scale_for_5_points_after_early_window",
        "status": status,
    }


def final_stage_observation(df_b: pd.DataFrame, col: str = "horizontal_rms") -> dict[str, Any]:
    """Compare last 10% mean vs previous 10% mean on a primary feature."""
    y = pd.to_numeric(df_b[col], errors="coerce").to_numpy(dtype=float)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 20:
        return {"status": "insufficient_points", "feature_col": col}
    k = max(1, int(math.floor(n * LATE_FRAC)))
    last = float(np.mean(y[-k:]))
    prev = float(np.mean(y[-2 * k : -k]))
    rel = float((last - prev) / abs(prev)) if abs(prev) > 1e-12 else float("nan")
    rapid = bool(np.isfinite(rel) and rel >= 0.25)
    return {
        "feature_col": col,
        "last_10pct_mean": last,
        "prev_10pct_mean": prev,
        "relative_increase_last_vs_prev": rel,
        "rapid_deterioration_evidence": rapid,
        "rule": "last_10pct_mean >= 1.25 * previous_10pct_mean on feature",
        "status": "ok",
    }


def build_hi_candidates(ranking: pd.DataFrame, analysis: pd.DataFrame) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    # Consider top ranked amplitude/impulsiveness features primarily
    priority_features = {"rms", "std", "peak", "peak_to_peak", "kurtosis", "crest_factor"}
    ranked = ranking[ranking["feature"].isin(priority_features)].copy()

    for _, row in ranked.iterrows():
        feature = row["feature"]
        channel = row["channel"]
        g = analysis[(analysis["feature"] == feature) & (analysis["channel"] == channel)]
        strengths: list[str] = []
        weaknesses: list[str] = []

        if row["n_bearings_meaningful_trend"] >= 4:
            strengths.append(
                f"meaningful trend on {int(row['n_bearings_meaningful_trend'])}/6 bearings"
            )
        else:
            weaknesses.append(
                f"meaningful trend on only {int(row['n_bearings_meaningful_trend'])}/6 bearings"
            )

        if row["median_abs_spearman"] >= 0.5:
            strengths.append(f"median |Spearman|={row['median_abs_spearman']:.3f}")
        elif row["median_abs_spearman"] < 0.3:
            weaknesses.append(f"weak median |Spearman|={row['median_abs_spearman']:.3f}")

        if row["direction_consistency"] >= 0.8:
            strengths.append(f"direction consistent ({row['trend_direction_summary']})")
        else:
            weaknesses.append(f"direction mixed/inconsistent ({row['trend_direction_summary']})")

        if np.isfinite(row["median_cv"]) and row["median_cv"] > 0.75:
            weaknesses.append(f"high noise (median CV={row['median_cv']:.3f})")
        elif np.isfinite(row["median_cv"]) and row["median_cv"] < 0.35:
            strengths.append(f"moderate/low noise (median CV={row['median_cv']:.3f})")

        if row["median_abs_late_stage_sensitivity"] >= 0.2:
            strengths.append("late-stage sensitivity observed")
        else:
            weaknesses.append("limited late-stage sensitivity")

        # Physical interpretability notes
        if feature in {"rms", "std", "peak", "peak_to_peak"}:
            strengths.append("physically interpretable vibration energy/amplitude measure")
        if feature == "kurtosis":
            strengths.append("sensitive to impulsive content / peakedness")
            weaknesses.append("can be bursty and non-monotonic under intermittent impacts")
        if feature == "crest_factor":
            strengths.append("captures peak relative to energy (impulsiveness)")
            weaknesses.append("unstable when RMS is small or peaks are intermittent")
        if feature in {"mean", "min", "max"} and feature != "max":
            weaknesses.append("mean/min often less prognostic for AC-coupled vibration")

        if row["rank"] <= 6 and row["n_bearings_meaningful_trend"] >= 3:
            status = "recommended_candidate"
        elif row["n_bearings_meaningful_trend"] >= 3:
            status = "secondary_candidate"
        else:
            status = "not_recommended"

        # skip pure location stats as primary HI except max as secondary
        if feature in {"mean", "min"}:
            status = "not_recommended"
            weaknesses.append("location statistics not preferred as primary HI")

        evidence = {
            "median_spearman": row["median_spearman"],
            "median_abs_spearman": row["median_abs_spearman"],
            "median_monotonicity": row["median_monotonicity"],
            "direction_consistency": row["direction_consistency"],
            "bearings_meaningful": int(row["n_bearings_meaningful_trend"]),
            "ranking_score": row["ranking_score"],
            "per_bearing_spearman": {
                r["bearing_id"]: r["spearman_vs_index"]
                for _, r in g.iterrows()
            },
        }

        candidates.append(
            {
                "candidate_feature": feature,
                "channel": channel,
                "feature_col": row["feature_col"],
                "rank": int(row["rank"]),
                "strengths": strengths,
                "weaknesses": weaknesses,
                "cross_bearing_evidence": evidence,
                "recommendation_status": status,
            }
        )

    # Keep recommended + secondary first
    order = {"recommended_candidate": 0, "secondary_candidate": 1, "not_recommended": 2}
    candidates.sort(key=lambda c: (order.get(c["recommendation_status"], 9), c["rank"]))

    return {
        "definition_notes": {
            "kurtosis": "Fisher excess kurtosis (Gaussian≈0)",
            "rms": "sqrt(mean(x^2))",
            "crest_factor": "abs_peak / RMS",
            "early_late_frac": EARLY_FRAC,
            "no_model_trained": True,
            "no_feature_fusion": True,
        },
        "candidates": candidates,
    }


def _style_ax(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("Measurement index")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def plot_bearing_feature(
    df_b: pd.DataFrame,
    col: str,
    out_path: Path,
    title: str,
    ylabel: str,
    smooth: bool = False,
) -> None:
    x = df_b["measurement_index"]
    y = pd.to_numeric(df_b[col], errors="coerce")
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    if smooth:
        ys = rolling_median(y, SMOOTH_WINDOW)
        ax.plot(x, y, color="0.75", linewidth=0.8, label="raw", alpha=0.7)
        ax.plot(x, ys, color="C0", linewidth=1.8, label=f"{SMOOTH_METHOD} w={SMOOTH_WINDOW}")
        ax.legend(loc="best")
    else:
        ax.plot(x, y, color="C0", linewidth=1.0)
    _style_ax(ax, title, ylabel)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def generate_plots(df: pd.DataFrame) -> list[str]:
    created: list[str] = []
    plot_specs = [
        ("horizontal_rms", "Horizontal RMS"),
        ("vertical_rms", "Vertical RMS"),
        ("horizontal_kurtosis", "Horizontal kurtosis (Fisher)"),
        ("vertical_kurtosis", "Vertical kurtosis (Fisher)"),
        ("horizontal_crest_factor", "Horizontal crest factor"),
        ("vertical_crest_factor", "Vertical crest factor"),
        ("horizontal_peak", "Horizontal absolute peak"),
        ("vertical_peak", "Vertical absolute peak"),
        ("horizontal_peak_to_peak", "Horizontal peak-to-peak"),
        ("vertical_peak_to_peak", "Vertical peak-to-peak"),
    ]

    for bearing_id in LEARNING_BEARINGS:
        df_b = df[df["bearing_id"] == bearing_id].sort_values("measurement_index")
        for col, label in plot_specs:
            fname = f"{bearing_id}_{col}.png"
            for smooth, root in ((False, PLOTS_RAW), (True, PLOTS_SMOOTHED)):
                out = root / bearing_id / fname
                title = f"{bearing_id}: {label}"
                if smooth:
                    title += " (exploratory smooth)"
                plot_bearing_feature(df_b, col, out, title, label, smooth=smooth)
                created.append(str(out.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    # Cross-bearing comparisons
    cross_features = [
        ("rms", "RMS"),
        ("kurtosis", "Kurtosis (Fisher)"),
        ("crest_factor", "Crest factor"),
        ("peak", "Absolute peak"),
        ("peak_to_peak", "Peak-to-peak"),
    ]
    for feat, label in cross_features:
        for channel in CHANNELS:
            col = f"{channel}_{feat}"
            for smooth, root, tag in (
                (False, PLOTS_RAW, "raw"),
                (True, PLOTS_SMOOTHED, "smoothed"),
            ):
                fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
                for bearing_id in LEARNING_BEARINGS:
                    df_b = df[df["bearing_id"] == bearing_id].sort_values("measurement_index")
                    x = df_b["measurement_index"]
                    y = pd.to_numeric(df_b[col], errors="coerce")
                    if smooth:
                        y = rolling_median(y, SMOOTH_WINDOW)
                    ax.plot(x, y, linewidth=1.2, label=bearing_id)
                _style_ax(
                    ax,
                    f"{channel.capitalize()} {label} across Learning_set bearings ({tag})",
                    f"{channel} {label}",
                )
                ax.legend(loc="best", fontsize=8, ncol=2)
                fig.tight_layout()
                out = root / f"cross_{channel}_{feat}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(out)
                plt.close(fig)
                created.append(str(out.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    # Horizontal vs vertical comparisons (overlay per bearing in small multiples avoided —
    # one figure per metric with two channels as subplots for each bearing would be huge.
    # Create summary scatter of median late-life values and trajectory overlays for RMS/kurtosis.
    for feat, label in (("rms", "RMS"), ("kurtosis", "Kurtosis (Fisher)")):
        for smooth, root, tag in (
            (False, PLOTS_RAW, "raw"),
            (True, PLOTS_SMOOTHED, "smoothed"),
        ):
            fig, axes = plt.subplots(3, 2, figsize=(12, 10), dpi=150, sharex=False)
            axes = axes.ravel()
            for i, bearing_id in enumerate(LEARNING_BEARINGS):
                ax = axes[i]
                df_b = df[df["bearing_id"] == bearing_id].sort_values("measurement_index")
                x = df_b["measurement_index"]
                yh = pd.to_numeric(df_b[f"horizontal_{feat}"], errors="coerce")
                yv = pd.to_numeric(df_b[f"vertical_{feat}"], errors="coerce")
                if smooth:
                    yh = rolling_median(yh, SMOOTH_WINDOW)
                    yv = rolling_median(yv, SMOOTH_WINDOW)
                ax.plot(x, yh, label="horizontal", linewidth=1.1)
                ax.plot(x, yv, label="vertical", linewidth=1.1)
                ax.set_title(bearing_id)
                ax.set_xlabel("Measurement index")
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7)
            fig.suptitle(f"Horizontal vs vertical {label} ({tag})", y=1.01)
            fig.tight_layout()
            out = root / f"hv_compare_{feat}.png"
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
            created.append(str(out.relative_to(PROJECT_ROOT)).replace("\\", "/"))

    return created


def write_report(
    df: pd.DataFrame,
    quality: dict[str, Any],
    analysis: pd.DataFrame,
    ranking: pd.DataFrame,
    hi: dict[str, Any],
    onset: dict[str, Any],
    final_stage: dict[str, Any],
) -> None:
    counts = (
        df.groupby("bearing_id")["measurement_index"].count().reindex(LEARNING_BEARINGS).fillna(0)
    )
    top = ranking.head(8)
    rec = [c for c in hi["candidates"] if c["recommendation_status"] == "recommended_candidate"]
    weak = ranking.sort_values("ranking_score").head(5)

    # Channel comparison: median ranking score horizontal vs vertical for key features
    ch_scores = (
        ranking.groupby("channel")["ranking_score"].median().to_dict()
        if len(ranking)
        else {}
    )
    best_channel = (
        max(ch_scores, key=ch_scores.get) if ch_scores else "undetermined"  # type: ignore[arg-type]
    )

    # Condition similarity: median |spearman| of horizontal_rms by condition
    cond_rows = analysis[
        (analysis["feature"] == "rms") & (analysis["channel"] == "horizontal")
    ]
    cond_summary = {}
    for cid, g in cond_rows.groupby("condition_id"):
        cond_summary[int(cid)] = {
            "bearings": g["bearing_id"].tolist(),
            "mean_abs_spearman": float(np.nanmean(np.abs(g["spearman_vs_index"]))),
            "trend_classes": g["trend_class"].tolist(),
        }

    lines: list[str] = []
    a = lines.append
    a("# STEP 4 — Complete Learning-Set Degradation Analysis")
    a("")
    a("## 1. Objective")
    a("")
    a(
        "Explore how measurable vibration characteristics evolve across complete "
        "PRONOSTIA run-to-failure trajectories and identify candidate signals for "
        "later health-indicator and RUL stages. **No ML training, RUL labels, "
        "maintenance decisions, or cost models were created.**"
    )
    a("")
    a("## 2. Dataset used")
    a("")
    a("- Dataset: IEEE PHM 2012 / PRONOSTIA (FEMTO)")
    a("- Subset: **Learning_set only** (complete run-to-failure)")
    a("- Path: `data/raw/PRONOSTIA/Learning_set/`")
    a("- Test_set and Full_Test_Set were **not** used for feature selection")
    a("")
    a("## 3. Six learning bearings")
    a("")
    a("| Bearing | Condition | Acc measurements processed |")
    a("|---------|-----------|----------------------------|")
    for b in LEARNING_BEARINGS:
        cond = b.replace("Bearing", "").split("_")[0]
        a(f"| {b} | {cond} | {int(counts.get(b, 0))} |")
    a("")
    a(f"**Total feature rows:** {len(df)}")
    a("")
    a("## 4. Data structure")
    a("")
    a(f"- Sampling frequency (documented): **{SAMPLING_FREQUENCY_HZ} Hz**")
    a(f"- Samples per acceleration file: **{SAMPLES_PER_FILE}**")
    a(f"- Measurement interval: **{MEASUREMENT_INTERVAL_S} s**")
    a("- File naming: `acc_XXXXX.csv`")
    a("- Ordering rule: sort by integer measurement index in filename (not filesystem order)")
    a("- Columns: hour, minute, second, microsecond, **horizontal accel**, **vertical accel**")
    a(f"- `elapsed_seconds = (measurement_index - 1) * {MEASUREMENT_INTERVAL_S}`")
    a("")
    a("## 5. Feature definitions")
    a("")
    a("| Feature | Definition |")
    a("|---------|------------|")
    a("| mean | arithmetic mean |")
    a("| std | population std (divisor n) |")
    a("| rms | sqrt(mean(x²)) |")
    a("| min / max | extrema |")
    a("| peak | max(|x|) |")
    a("| peak_to_peak | max(x) − min(x) |")
    a("| kurtosis | **Fisher excess kurtosis** m4/m2² − 3 (Gaussian ≈ 0) |")
    a("| crest_factor | peak / RMS (NaN if RMS ≈ 0) |")
    a("")
    a("Features computed separately for horizontal and vertical channels.")
    a("No trajectory normalization with future information. No smoothing during extraction.")
    a("")
    a("## 6. Data-quality results")
    a("")
    a(f"- All bearings successful: **{quality.get('all_bearings_successful')}**")
    a(f"- Total NaN feature values: **{quality.get('total_nan_values')}**")
    a(f"- Total Inf feature values: **{quality.get('total_inf_values')}**")
    a(f"- Zero-RMS rows: **{quality.get('zero_rms_rows')}**")
    a(f"- Failed/invalid files: **{len(quality.get('invalid_or_failed_files', []))}**")
    a(f"- Chronological order OK: **{quality.get('chronological_order_ok')}**")
    a(f"- Issue type counts: `{quality.get('issue_type_counts', {})}`")
    a("")
    a("Per-bearing success:")
    a("")
    for bq in quality.get("bearings", []):
        a(
            f"- {bq['bearing_id']}: success={bq['success']}, "
            f"processed={bq['n_measurements_processed']}/{bq['n_acc_files_found']}, "
            f"failed_files={bq['n_failed_files']}"
        )
    a("")
    a("## 7. Raw feature observations")
    a("")
    a(
        "Raw plots are stored under `experiments/results/features/plots/raw/`. "
        "Primary evidence is the unsmoothed series. Across learning bearings, "
        "amplitude-related features (RMS, peak, peak-to-peak, std) typically show "
        "elevated late-life activity relative to early life on at least some bearings, "
        "with substantial bearing-to-bearing variability in path shape and noise."
    )
    a("")
    a("## 8. Smoothed feature observations")
    a("")
    a(
        f"Exploratory smoothing only: **{SMOOTH_METHOD}**, window **{SMOOTH_WINDOW}** "
        f"measurements (≈ {SMOOTH_WINDOW * MEASUREMENT_INTERVAL_S:.0f} s). "
        "Smoothed plots are under `plots/smoothed/` and do **not** overwrite raw features. "
        "Smoothing helps visualize long-term drift but can mask short impulsive events "
        "that kurtosis/crest factor are intended to capture."
    )
    a("")
    a("## 9. Cross-bearing comparison")
    a("")
    a(
        "Cross-bearing overlay plots show that degradation paths are **not identical** "
        "across bearings, even within the same operating condition. Condition 1 bearings "
        "are longer-lived on average (especially Bearing1_1), while Condition 3 trajectories "
        "are shorter. Trend direction for a given feature is more consistent for amplitude "
        "features than for impulsiveness features."
    )
    a("")
    a("Condition-wise horizontal RMS trend summary:")
    a("")
    for cid, info in sorted(cond_summary.items()):
        a(
            f"- Condition {cid}: mean |Spearman|={info['mean_abs_spearman']:.3f}, "
            f"classes={info['trend_classes']}"
        )
    a("")
    a("## 10. Quantitative trend analysis")
    a("")
    a(
        f"Early/late windows fixed a priori at first/last **{EARLY_FRAC*100:.0f}%** of each "
        "trajectory. Metrics: Spearman/Pearson vs measurement index, monotonicity, "
        "trend strength (|Spearman|), CV, early/late means, relative change, late-stage sensitivity."
    )
    a("")
    a(
        "High Spearman does **not** automatically imply a good prognostic indicator; "
        "cross-bearing consistency, noise, and late-stage behavior are also required."
    )
    a("")
    a("## 11. Feature ranking")
    a("")
    a("Ranking aggregates all six learning bearings without training a predictive model.")
    a("")
    a("| Rank | Feature | Channel | Meaningful bearings | Median |Spearman| | Direction | Score |")
    a("|------|---------|---------|---------------------|-----------------|-----------|-------|")
    for _, r in top.iterrows():
        a(
            f"| {int(r['rank'])} | {r['feature']} | {r['channel']} | "
            f"{int(r['n_bearings_meaningful_trend'])}/6 | {r['median_abs_spearman']:.3f} | "
            f"{r['trend_direction_summary']} | {r['ranking_score']:.3f} |"
        )
    a("")
    a("## 12. Degradation-stage observations")
    a("")
    a(
        "Stages were **not** hard-coded as labels. Visual/statistical inspection suggests "
        "many trajectories are compatible with a rough progression: relatively stable early "
        "life → progressive change → stronger late-life activity. Onset was estimated with a "
        "transparent rule on horizontal RMS (rolling median baseline + 3×scale, sustained 5 points)."
    )
    a("")
    for b in LEARNING_BEARINGS:
        o = onset.get(b, {})
        f = final_stage.get(b, {})
        a(
            f"- **{b}**: onset status=`{o.get('status')}`, "
            f"onset_index={o.get('onset_measurement_index')}, "
            f"rapid_final_stage={f.get('rapid_deterioration_evidence')}"
        )
    a("")
    a("## 13. Candidate health indicators")
    a("")
    if rec:
        for c in rec[:6]:
            a(
                f"- **{c['feature_col']}** [{c['recommendation_status']}]: "
                f"strengths={c['strengths'][:3]}; weaknesses={c['weaknesses'][:2]}"
            )
    else:
        a("- No feature met the strict recommended_candidate criteria; see secondary candidates in JSON.")
        sec = [c for c in hi["candidates"] if c["recommendation_status"] == "secondary_candidate"]
        for c in sec[:6]:
            a(f"- **{c['feature_col']}** (secondary): score rank {c['rank']}")
    a("")
    a("Full candidate details: `health_indicator_candidates.json`.")
    a("")
    a("## 14. Limitations")
    a("")
    a("- Learning_set only (n=6 bearings); generalization to Test_set is not claimed.")
    a("- Time-domain features only; frequency/envelope features not yet studied.")
    a("- Operating condition effects are confounded with bearing identity.")
    a("- Onset rule is heuristic, not a validated physics failure threshold.")
    a("- No RUL labels, cost models, or maintenance policies in this step.")
    a("- Ranking score is a transparent heuristic, not an optimized prognostic metric.")
    a("")
    a("## 15. Recommended next step")
    a("")
    a(
        "Construct a **transparent health indicator** from a small set of robust "
        "amplitude-based candidates (validated on Learning_set only so far), document "
        "normalization without future leakage, then define RUL only after HI behavior "
        "is reviewed — still without training complex black-box models prematurely. "
        "Hold out Test_set / Full_Test_Set until the HI definition is frozen."
    )
    a("")
    a("---")
    a("")
    a("## Explicit answers")
    a("")
    top_feats = ", ".join(
        f"{r['channel']}_{r['feature']}" for _, r in top.head(5).iterrows()
    )
    weak_feats = ", ".join(
        f"{r['channel']}_{r['feature']}" for _, r in weak.iterrows()
    )
    a(f"**A. Strongest degradation trends:** {top_feats}")
    a("")
    consistent = ranking.sort_values(
        ["direction_consistency", "median_abs_spearman"], ascending=False
    ).head(5)
    a(
        "**B. Most consistent across bearings:** "
        + ", ".join(
            f"{r['channel']}_{r['feature']} (consistency={r['direction_consistency']:.2f})"
            for _, r in consistent.iterrows()
        )
    )
    a("")
    noisy = analysis.groupby("feature_col")["trend_class"].apply(
        lambda s: (s == "highly_noisy").mean()
    ).sort_values(ascending=False)
    a(
        "**C. Noisiest features (highest fraction highly_noisy across bearings):** "
        + ", ".join(f"{k}={v:.2f}" for k, v in list(noisy.head(5).items()))
    )
    a("")
    a(
        f"**D. Horizontal vs vertical:** median ranking score by channel = {ch_scores}. "
        f"Preferred channel by this aggregate: **{best_channel}** "
        "(still verify per-feature; do not discard the other channel yet)."
    )
    a("")
    if len(ranking):
        dom = ranking.iloc[0]
        gap = (
            float(ranking.iloc[0]["ranking_score"] - ranking.iloc[1]["ranking_score"])
            if len(ranking) > 1
            else float("nan")
        )
        a(
            f"**E. Single-feature dominance:** top is `{dom['channel']}_{dom['feature']}` "
            f"with score {dom['ranking_score']:.3f}; gap to #2 ≈ {gap:.3f}. "
            + (
                "No overwhelming single-feature monopoly — multi-feature caution remains."
                if not np.isfinite(gap) or gap < 0.1
                else "Leads the ranking but should still be cross-checked for noise and condition effects."
            )
        )
    a("")
    a(
        "**F. Similarity across operating conditions:** trajectories share a broad "
        "early-stable to late-elevated pattern for amplitude features, but lifespan, "
        "noise, and path shape differ by condition/bearing. Not interchangeable."
    )
    a("")
    n_onset = sum(
        1
        for b in LEARNING_BEARINGS
        if str(onset.get(b, {}).get("status", "")).startswith("estimated")
    )
    n_onset_conf = sum(
        1 for b in LEARNING_BEARINGS if onset.get(b, {}).get("status") == "estimated"
    )
    a(
        f"**G. Degradation onset evidence:** heuristic onset estimated for "
        f"**{n_onset}/6** bearings on horizontal RMS "
        f"({n_onset_conf}/6 with status=`estimated`, others low-confidence early or undetermined). "
        "Onset is plausible for some bearings but not uniquely defined."
    )
    a("")
    n_rapid = sum(
        1
        for b in LEARNING_BEARINGS
        if final_stage.get(b, {}).get("rapid_deterioration_evidence") is True
    )
    a(
        f"**H. Rapid final deterioration:** evidence under the fixed last-vs-previous 10% rule "
        f"for **{n_rapid}/6** bearings on horizontal RMS. Present in some but not all trajectories."
    )
    a("")
    a(
        "**I. Is a health indicator scientifically defensible?** "
        "**Conditionally yes** as a research construct based on amplitude-related features "
        "with partial cross-bearing support, provided it remains transparent, avoids "
        "test-set leakage, and is not oversold as a universal failure predictor from n=6 alone."
    )
    a("")
    a(
        "**J. Before RUL labels:** freeze a small HI definition; document scaling without "
        "future leakage; re-check monotonicity on Learning_set; only then derive RUL from "
        "complete RTF trajectories with an explicit failure definition; keep Test_set truncated "
        "evaluation separate."
    )
    a("")
    a(f"**Least useful (lowest ranking scores):** {weak_feats}")
    a("")

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_summary(
    df: pd.DataFrame,
    quality: dict[str, Any],
    ranking: pd.DataFrame,
    hi: dict[str, Any],
    onset: dict[str, Any],
    final_stage: dict[str, Any],
) -> None:
    counts = {
        b: int((df["bearing_id"] == b).sum()) for b in LEARNING_BEARINGS
    }
    rec = [
        c["feature_col"]
        for c in hi["candidates"]
        if c["recommendation_status"] == "recommended_candidate"
    ]
    if not rec:
        rec = [
            c["feature_col"]
            for c in hi["candidates"]
            if c["recommendation_status"] == "secondary_candidate"
        ][:5]
    top_cross = (
        ranking.sort_values(
            ["n_bearings_meaningful_trend", "direction_consistency", "median_abs_spearman"],
            ascending=False,
        )
        .head(5)["feature_col"]
        .tolist()
        if len(ranking)
        else []
    )
    ch_scores = (
        ranking.groupby("channel")["ranking_score"].median().to_dict()
        if len(ranking)
        else {}
    )
    recommended_channels = sorted(ch_scores, key=lambda c: ch_scores[c], reverse=True)

    summary = {
        "step": 4,
        "title": "Complete Learning-set degradation analysis",
        "bearings_processed": list(LEARNING_BEARINGS),
        "measurements_per_bearing": counts,
        "total_measurements": int(len(df)),
        "feature_count": int(
            len([c for c in df.columns if c.startswith("horizontal_") or c.startswith("vertical_")])
        ),
        "invalid_files": quality.get("invalid_or_failed_files", []),
        "missing_values": quality.get("total_nan_values", 0),
        "top_candidate_features": rec[:8],
        "strongest_cross_bearing_features": top_cross,
        "recommended_channels": recommended_channels,
        "degradation_onset_observations": onset,
        "final_stage_observations": final_stage,
        "smoothing": {
            "method": SMOOTH_METHOD,
            "window_measurements": SMOOTH_WINDOW,
            "applies_to": "exploratory_plots_only",
        },
        "early_late_frac": EARLY_FRAC,
        "all_bearings_successful": quality.get("all_bearings_successful"),
        "next_step": (
            "Define a transparent health indicator from robust amplitude candidates "
            "on Learning_set only; do not generate RUL labels until HI review is complete."
        ),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_RAW.mkdir(parents=True, exist_ok=True)
    PLOTS_SMOOTHED.mkdir(parents=True, exist_ok=True)

    print("Loading / extracting features...")
    df, quality = ensure_features()
    print(f"Feature rows: {len(df)}")

    print("Quantitative analysis...")
    analysis = run_quantitative_analysis(df)
    print(f"Wrote {ANALYSIS_CSV}")

    print("Feature ranking...")
    ranking = run_feature_ranking(analysis)
    print(f"Wrote {RANKING_CSV}")

    print("Degradation onset / final-stage heuristics...")
    onset: dict[str, Any] = {}
    final_stage: dict[str, Any] = {}
    for bearing_id in LEARNING_BEARINGS:
        df_b = df[df["bearing_id"] == bearing_id].sort_values("measurement_index")
        onset[bearing_id] = estimate_degradation_onset(df_b, "horizontal_rms")
        final_stage[bearing_id] = final_stage_observation(df_b, "horizontal_rms")

    print("Health-indicator candidates...")
    hi = build_hi_candidates(ranking, analysis)
    HI_CANDIDATES_JSON.write_text(json.dumps(hi, indent=2), encoding="utf-8")

    print("Generating plots (raw + smoothed)...")
    created = generate_plots(df)
    print(f"Created {len(created)} plot files")

    print("Writing report and summary...")
    write_report(df, quality, analysis, ranking, hi, onset, final_stage)
    write_summary(df, quality, ranking, hi, onset, final_stage)

    print("Done.")
    print(f"  {FEATURES_CSV}")
    print(f"  {QUALITY_JSON}")
    print(f"  {ANALYSIS_CSV}")
    print(f"  {RANKING_CSV}")
    print(f"  {HI_CANDIDATES_JSON}")
    print(f"  {REPORT_MD}")
    print(f"  {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
