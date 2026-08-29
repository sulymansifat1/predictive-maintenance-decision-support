"""RUL evaluation metrics including PHM-style asymmetric score."""

from __future__ import annotations

from typing import Any

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.mean(np.abs(yp - yt)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def mape_safe(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """MAPE with absolute-value denominator floor to reduce RUL≈0 instability.

    MAPE is unstable near zero RUL; this variant uses max(|y|, eps) and is
    reported only with that caveat. Default eps=1 second.
    """
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt), eps)
    return float(np.mean(np.abs(yp - yt) / denom) * 100.0)


def phm_asymmetric_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_name: str = "measurements",
) -> float:
    """IEEE PHM 2012-style asymmetric RUL score (sum of per-sample penalties).

    Definition (challenge-style)::

        Er = y_pred - y_true
        s(Er) = exp(-Er / 13) - 1   if Er < 0   (early / underestimate RUL)
        s(Er) = exp(+Er / 10) - 1   if Er >= 0  (late / overestimate RUL)

    Late predictions are penalized more steeply. Lower total score is better.

    ``y_true`` / ``y_pred`` should be in the same unit. For STEP 6 we apply this
    to **RUL in measurements** (≈10 s each) unless otherwise noted, because the
    original constants were tuned for time-like units of moderate magnitude.
    """
    yt, yp = _finite_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    er = yp - yt
    s = np.where(er < 0, np.exp(-er / 13.0) - 1.0, np.exp(er / 10.0) - 1.0)
    return float(np.sum(s))


def error_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt, yp = _finite_pair(y_true, y_pred)
    err = yp - yt
    abs_err = np.abs(err)
    if yt.size == 0:
        return {
            "mean_error": float("nan"),
            "median_error": float("nan"),
            "error_std": float("nan"),
            "bias": float("nan"),
            "max_absolute_error": float("nan"),
            "pct_within_10pct": float("nan"),
            "pct_within_20pct": float("nan"),
            "pct_within_30pct": float("nan"),
        }
    # percentage bands unstable near zero RUL — use relative to max(|y|, 1.0)
    denom = np.maximum(np.abs(yt), 1.0)
    rel = abs_err / denom
    return {
        "mean_error": float(np.mean(err)),
        "median_error": float(np.median(err)),
        "error_std": float(np.std(err)),
        "bias": float(np.mean(err)),
        "max_absolute_error": float(np.max(abs_err)),
        "pct_within_10pct": float(np.mean(rel <= 0.10) * 100.0),
        "pct_within_20pct": float(np.mean(rel <= 0.20) * 100.0),
        "pct_within_30pct": float(np.mean(rel <= 0.30) * 100.0),
    }


def life_stage_masks(y_true: np.ndarray) -> dict[str, np.ndarray]:
    """Fixed a priori life stages from held-out bearing RUL percentiles.

    EARLY: RUL > 66th percentile
    MID:   33rd < RUL <= 66th
    LATE:  RUL <= 33rd percentile

    Percentiles are computed on the provided y_true vector (held-out bearing).
    Boundaries are not tuned after seeing model errors.
    """
    yt = np.asarray(y_true, dtype=float)
    finite = np.isfinite(yt)
    if finite.sum() == 0:
        z = np.zeros_like(yt, dtype=bool)
        return {"early": z, "mid": z, "late": z}
    p33 = float(np.nanpercentile(yt[finite], 33))
    p66 = float(np.nanpercentile(yt[finite], 66))
    early = finite & (yt > p66)
    mid = finite & (yt > p33) & (yt <= p66)
    late = finite & (yt <= p33)
    return {"early": early, "mid": mid, "late": late}


def stage_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    masks = life_stage_masks(y_true)
    out: dict[str, float] = {}
    for name, m in masks.items():
        if m.sum() == 0:
            out[f"{name}_MAE"] = float("nan")
            out[f"{name}_RMSE"] = float("nan")
        else:
            out[f"{name}_MAE"] = mae(y_true[m], y_pred[m])
            out[f"{name}_RMSE"] = rmse(y_true[m], y_pred[m])
    return out


def comprehensive_metrics(
    y_true_seconds: np.ndarray,
    y_pred_seconds: np.ndarray,
    measurement_interval_s: float = 10.0,
) -> dict[str, Any]:
    """Full metric bundle.

    PHM asymmetric score is computed on **RUL in hours** so the classic
    constants (10 / 13) remain numerically stable for multi-hour trajectories.
    Applying the same constants to raw seconds or measurement indices produces
    overflow (exp of huge Er). Documented in STEP 6 report.
    """
    del measurement_interval_s  # retained for API compatibility
    yt = np.asarray(y_true_seconds, dtype=float)
    yp = np.asarray(y_pred_seconds, dtype=float)
    yt_h = yt / 3600.0
    yp_h = yp / 3600.0
    stats = error_stats(yt, yp)
    stages = stage_metrics(yt, yp)
    return {
        "MAE": mae(yt, yp),
        "RMSE": rmse(yt, yp),
        "R2": r2_score(yt, yp),
        "MAPE_safe_eps1s": mape_safe(yt, yp, eps=1.0),
        "PHM_score": phm_asymmetric_score(yt_h, yp_h, unit_name="hours"),
        "PHM_score_unit": "hours",
        **stages,
        **stats,
    }


def _finite_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch {yt.shape} vs {yp.shape}")
    m = np.isfinite(yt) & np.isfinite(yp)
    return yt[m], yp[m]
