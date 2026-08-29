"""Time-domain vibration feature definitions for degradation analysis.

All features are computed on a 1-D real-valued signal segment ``x``.
No smoothing or trajectory-level normalization is applied here.

Kurtosis definition
-------------------
This module uses **Fisher excess kurtosis** (also called Fisher kurtosis):

    kurtosis_fisher = E[(x - mu)^4] / sigma^4  -  3

where ``mu`` is the sample mean and ``sigma`` is the sample standard deviation
(population form: divisor ``n`` for central moments, matching a consistent
batch definition). Under this definition a Gaussian signal has kurtosis ≈ 0.

Pearson kurtosis would be Fisher + 3 (Gaussian ≈ 3). Only Fisher is used
project-wide for STEP 4 so values remain comparable across bearings.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

EPS = 1e-12

FEATURE_NAMES = (
    "mean",
    "std",
    "rms",
    "min",
    "max",
    "peak",
    "peak_to_peak",
    "kurtosis",
    "crest_factor",
)


def _as_1d_float(x: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("signal is empty")
    return arr


def signal_mean(x: np.ndarray | list[float]) -> float:
    """Arithmetic mean of the signal samples."""
    arr = _as_1d_float(x)
    return float(np.mean(arr))


def signal_std(x: np.ndarray | list[float]) -> float:
    """Population standard deviation (divisor n)."""
    arr = _as_1d_float(x)
    return float(np.std(arr, ddof=0))


def signal_rms(x: np.ndarray | list[float]) -> float:
    """Root-mean-square: sqrt(mean(x^2))."""
    arr = _as_1d_float(x)
    return float(np.sqrt(np.mean(arr * arr)))


def signal_min(x: np.ndarray | list[float]) -> float:
    """Minimum sample value."""
    return float(np.min(_as_1d_float(x)))


def signal_max(x: np.ndarray | list[float]) -> float:
    """Maximum sample value."""
    return float(np.max(_as_1d_float(x)))


def signal_peak(x: np.ndarray | list[float]) -> float:
    """Absolute peak: max(|x|)."""
    arr = _as_1d_float(x)
    return float(np.max(np.abs(arr)))


def signal_peak_to_peak(x: np.ndarray | list[float]) -> float:
    """Peak-to-peak amplitude: max(x) - min(x)."""
    arr = _as_1d_float(x)
    return float(np.max(arr) - np.min(arr))


def signal_kurtosis_fisher(x: np.ndarray | list[float]) -> float:
    """Fisher excess kurtosis: m4 / m2^2 - 3 (Gaussian ≈ 0).

    Uses population central moments (divisor n). Returns NaN if variance is
    effectively zero (undefined kurtosis).
    """
    arr = _as_1d_float(x)
    mu = np.mean(arr)
    centered = arr - mu
    m2 = float(np.mean(centered * centered))
    if m2 <= EPS:
        return float("nan")
    m4 = float(np.mean(centered**4))
    return m4 / (m2 * m2) - 3.0


def signal_crest_factor(x: np.ndarray | list[float], eps: float = EPS) -> float:
    """Crest factor: absolute_peak / RMS with numerical guard on RMS.

    If RMS is below ``eps``, returns NaN (undefined / unstable).
    """
    arr = _as_1d_float(x)
    rms = signal_rms(arr)
    if rms <= eps:
        return float("nan")
    return signal_peak(arr) / rms


def compute_channel_features(x: np.ndarray | list[float]) -> dict[str, float]:
    """Compute the full STEP-4 feature set for one channel."""
    arr = _as_1d_float(x)
    return {
        "mean": signal_mean(arr),
        "std": signal_std(arr),
        "rms": signal_rms(arr),
        "min": signal_min(arr),
        "max": signal_max(arr),
        "peak": signal_peak(arr),
        "peak_to_peak": signal_peak_to_peak(arr),
        "kurtosis": signal_kurtosis_fisher(arr),
        "crest_factor": signal_crest_factor(arr),
    }


def prefix_features(features: Mapping[str, float], prefix: str) -> dict[str, float]:
    """Prefix feature keys (e.g. ``horizontal_`` / ``vertical_``)."""
    return {f"{prefix}{name}": float(value) for name, value in features.items()}
