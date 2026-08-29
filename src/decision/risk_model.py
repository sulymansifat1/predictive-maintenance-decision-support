"""Empirical uncertainty and failure-risk estimation for RUL decision support.

Leakage Rule:
Empirical error distributions MUST be constructed strictly from training/validation
folds. The outer held-out test bearing must NEVER be used to construct its own
uncertainty or failure-risk model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class UncertaintyInterval:
    """Empirical bounds on true RUL derived from training predictive errors."""

    predicted_rul: float
    lower_80: float
    upper_80: float
    lower_90: float
    upper_90: float
    lower_95: float
    upper_95: float
    std_error: float
    median_absolute_error: float

    def to_dict(self) -> dict[str, float]:
        return {
            "predicted_rul": self.predicted_rul,
            "lower_80": self.lower_80,
            "upper_80": self.upper_80,
            "lower_90": self.lower_90,
            "upper_90": self.upper_90,
            "lower_95": self.lower_95,
            "upper_95": self.upper_95,
            "std_error": self.std_error,
            "median_absolute_error": self.median_absolute_error,
        }


class EmpiricalRiskModel:
    """Estimates failure probability P(RUL <= H) and empirical uncertainty intervals."""

    def __init__(self, training_errors: np.ndarray | list[float]):
        """Initialize with training fold residual errors (error = predicted - actual)."""
        errs = np.asarray(training_errors, dtype=float).reshape(-1)
        errs = errs[np.isfinite(errs)]
        if len(errs) == 0:
            raise ValueError("EmpiricalRiskModel requires non-empty finite training errors")
        self.errors = np.sort(errs)
        self.n_samples = len(self.errors)
        self.mean_error = float(np.mean(self.errors))
        self.median_error = float(np.median(self.errors))
        self.std_error = float(np.std(self.errors))
        self.median_abs_error = float(np.median(np.abs(self.errors)))

    def estimate_failure_probability(
        self, predicted_rul: float, horizon_seconds: float
    ) -> float:
        """Estimate P(actual RUL <= horizon_seconds | predicted_rul).

        Since actual_RUL = predicted_RUL - error:
        actual_RUL <= H  <=>  error >= predicted_RUL - H.
        """
        if horizon_seconds <= 0.0:
            # Immediate horizon: failure probability is probability that actual RUL <= 0
            threshold = predicted_rul
        else:
            threshold = predicted_rul - horizon_seconds

        # Fraction of training errors >= threshold
        # Using searchsorted on sorted errors for speed and precision
        idx = np.searchsorted(self.errors, threshold, side="left")
        count_ge = self.n_samples - idx
        prob = float(count_ge / self.n_samples)
        return float(np.clip(prob, 0.0, 1.0))

    def compute_uncertainty_interval(self, predicted_rul: float) -> UncertaintyInterval:
        """Compute empirical uncertainty intervals for the given point prediction.

        Actual RUL = predicted_rul - error.
        Lower quantile of actual RUL corresponds to upper quantile of error.
        """
        # Quantiles of error
        q10_err = float(np.percentile(self.errors, 10))
        q90_err = float(np.percentile(self.errors, 90))
        q05_err = float(np.percentile(self.errors, 5))
        q95_err = float(np.percentile(self.errors, 95))
        q025_err = float(np.percentile(self.errors, 2.5))
        q975_err = float(np.percentile(self.errors, 97.5))

        # True RUL = pred - error
        lower_80 = max(0.0, predicted_rul - q90_err)
        upper_80 = max(0.0, predicted_rul - q10_err)
        lower_90 = max(0.0, predicted_rul - q95_err)
        upper_90 = max(0.0, predicted_rul - q05_err)
        lower_95 = max(0.0, predicted_rul - q975_err)
        upper_95 = max(0.0, predicted_rul - q025_err)

        return UncertaintyInterval(
            predicted_rul=predicted_rul,
            lower_80=lower_80,
            upper_80=upper_80,
            lower_90=lower_90,
            upper_90=upper_90,
            lower_95=lower_95,
            upper_95=upper_95,
            std_error=self.std_error,
            median_absolute_error=self.median_abs_error,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "mean_error": self.mean_error,
            "median_error": self.median_error,
            "std_error": self.std_error,
            "median_abs_error": self.median_abs_error,
            "error_p10": float(np.percentile(self.errors, 10)),
            "error_p90": float(np.percentile(self.errors, 90)),
        }
