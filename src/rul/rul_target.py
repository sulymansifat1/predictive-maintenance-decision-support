"""Run-to-failure RUL ground-truth construction and validation.

For a complete trajectory with ``N`` sequential measurements and 1-based
measurement index ``t``:

    RUL_measurements = N - t
    RUL_seconds      = (N - t) * measurement_interval_s
    RUL_minutes      = RUL_seconds / 60
    RUL_hours        = RUL_seconds / 3600

The final measurement therefore has RUL = 0. ``N`` is used only to form the
target and must never be used as a model input feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

DEFAULT_MEASUREMENT_INTERVAL_S = 10.0


@dataclass(frozen=True)
class RULSeries:
    """RUL targets aligned with a measurement sequence."""

    measurement_index: np.ndarray
    n_measurements: int
    rul_measurements: np.ndarray
    rul_seconds: np.ndarray
    rul_minutes: np.ndarray
    rul_hours: np.ndarray
    measurement_interval_s: float


class RULTargetError(ValueError):
    """Raised when a measurement sequence is invalid for RUL construction."""


def compute_rul_from_index(
    measurement_index: int | float,
    n_measurements: int,
    measurement_interval_s: float = DEFAULT_MEASUREMENT_INTERVAL_S,
) -> dict[str, float]:
    """Compute RUL quantities for a single measurement index ``t``."""
    if n_measurements < 1:
        raise RULTargetError(f"n_measurements must be >= 1, got {n_measurements}")
    if measurement_interval_s <= 0:
        raise RULTargetError(
            f"measurement_interval_s must be > 0, got {measurement_interval_s}"
        )
    t = int(measurement_index)
    if t < 1 or t > n_measurements:
        raise RULTargetError(
            f"measurement_index t={t} outside valid range [1, {n_measurements}]"
        )
    rul_m = n_measurements - t
    if rul_m < 0:
        raise RULTargetError("RUL became negative")
    rul_s = rul_m * float(measurement_interval_s)
    return {
        "RUL_measurements": float(rul_m),
        "RUL_seconds": float(rul_s),
        "RUL_minutes": float(rul_s / 60.0),
        "RUL_hours": float(rul_s / 3600.0),
    }


def build_rul_series(
    measurement_indices: Sequence[int] | np.ndarray,
    measurement_interval_s: float = DEFAULT_MEASUREMENT_INTERVAL_S,
    n_measurements: int | None = None,
) -> RULSeries:
    """Build RUL targets for a full ordered measurement sequence.

    Parameters
    ----------
    measurement_indices:
        1-based indices for the trajectory (must be chronologically ordered).
    measurement_interval_s:
        Spacing between successive measurements (PRONOSTIA: 10 s).
    n_measurements:
        Final trajectory length ``N``. Defaults to ``max(indices)`` when the
        sequence is a complete 1..N trajectory; for complete Learning-set
        bearings this equals ``len(indices)`` when indices are 1..N contiguous.
    """
    idx = np.asarray(list(measurement_indices), dtype=int)
    if idx.size == 0:
        raise RULTargetError("empty measurement sequence")
    if n_measurements is None:
        # For complete RTF Learning-set files, N is the number of measurements.
        n_measurements = int(idx.size)

    validate_measurement_sequence(idx, n_measurements=n_measurements)

    rul_m = n_measurements - idx
    if np.any(rul_m < 0):
        raise RULTargetError("negative RUL detected")
    rul_s = rul_m.astype(float) * float(measurement_interval_s)
    return RULSeries(
        measurement_index=idx,
        n_measurements=int(n_measurements),
        rul_measurements=rul_m.astype(float),
        rul_seconds=rul_s,
        rul_minutes=rul_s / 60.0,
        rul_hours=rul_s / 3600.0,
        measurement_interval_s=float(measurement_interval_s),
    )


def validate_measurement_sequence(
    measurement_indices: Sequence[int] | np.ndarray,
    n_measurements: int | None = None,
) -> None:
    """Validate chronological ordering and basic sequence integrity."""
    idx = np.asarray(list(measurement_indices), dtype=int)
    if idx.size == 0:
        raise RULTargetError("empty sequence")
    if np.any(np.diff(idx) < 0):
        raise RULTargetError("measurement indices are not chronologically ordered")
    if np.any(idx < 1):
        raise RULTargetError("measurement indices must be >= 1")
    if len(np.unique(idx)) != len(idx):
        raise RULTargetError("duplicate measurement indices")
    if n_measurements is not None:
        if n_measurements < int(idx.max()):
            raise RULTargetError(
                f"n_measurements={n_measurements} < max index {int(idx.max())}"
            )


def validate_rul_series(series: RULSeries) -> None:
    """Validate RUL monotonicity, endpoint, non-negativity, and interval."""
    if series.measurement_interval_s != DEFAULT_MEASUREMENT_INTERVAL_S:
        # Allow other intervals only if positive; PRONOSTIA default is 10 s.
        if series.measurement_interval_s <= 0:
            raise RULTargetError("invalid measurement interval")

    if np.any(series.rul_measurements < 0):
        raise RULTargetError("negative RUL_measurements")
    if np.any(series.rul_seconds < 0):
        raise RULTargetError("negative RUL_seconds")

    # Final sample in chronological order must be 0 when sequence includes end.
    order = np.argsort(series.measurement_index, kind="mergesort")
    last = order[-1]
    if float(series.rul_measurements[last]) != 0.0:
        # Only require zero if last index equals N
        if int(series.measurement_index[last]) == series.n_measurements:
            raise RULTargetError("final RUL_measurements must be 0")

    # Monotonic non-increasing along chronological order
    rul_ord = series.rul_measurements[order]
    if np.any(np.diff(rul_ord) > 0):
        raise RULTargetError("RUL is not monotonically non-increasing over time")

    # Interval assumption check on seconds conversion
    expected_s = series.rul_measurements * series.measurement_interval_s
    if not np.allclose(series.rul_seconds, expected_s):
        raise RULTargetError("RUL_seconds inconsistent with interval assumption")
    if not np.allclose(series.rul_minutes, series.rul_seconds / 60.0):
        raise RULTargetError("RUL_minutes conversion error")
    if not np.allclose(series.rul_hours, series.rul_seconds / 3600.0):
        raise RULTargetError("RUL_hours conversion error")


def attach_rul_to_bearing_frame(
    df_bearing: pd.DataFrame,
    measurement_interval_s: float = DEFAULT_MEASUREMENT_INTERVAL_S,
    index_col: str = "measurement_index",
) -> pd.DataFrame:
    """Attach RUL columns to a single-bearing feature frame.

    ``N`` is derived as the number of rows (complete Learning-set trajectory),
    not stored as an input feature column.
    """
    if df_bearing.empty:
        raise RULTargetError("empty bearing frame")
    work = df_bearing.sort_values(index_col, kind="mergesort").copy()
    idx = work[index_col].to_numpy(dtype=int)
    n = int(len(work))
    series = build_rul_series(idx, measurement_interval_s=measurement_interval_s, n_measurements=n)
    # Re-align if indices are not 1..N contiguous: still use N=len for complete RTF
    # but compute RUL from position in sorted complete trajectory (1..N ranks).
    # Spec: RUL_measurements = N - t with t measurement index.
    # For PRONOSTIA Learning_set, indices are 1..N contiguous.
    if int(idx.min()) == 1 and int(idx.max()) == n and len(np.unique(idx)) == n:
        series = build_rul_series(idx, measurement_interval_s=measurement_interval_s, n_measurements=n)
    else:
        # Fallback: treat sorted position as t' = 1..N while preserving index column
        t_pos = np.arange(1, n + 1, dtype=int)
        series = build_rul_series(
            t_pos, measurement_interval_s=measurement_interval_s, n_measurements=n
        )
        # Map RUL by position; still valid for complete trajectories with gaps
    validate_rul_series(series)

    out = work.copy()
    # If indices are standard 1..N, use index-based RUL; else position-based already in series
    if int(idx.min()) == 1 and int(idx.max()) == n and len(np.unique(idx)) == n:
        rul = build_rul_series(idx, measurement_interval_s=measurement_interval_s, n_measurements=n)
        validate_rul_series(rul)
        out["RUL_measurements"] = rul.rul_measurements
        out["RUL_seconds"] = rul.rul_seconds
        out["RUL_minutes"] = rul.rul_minutes
        out["RUL_hours"] = rul.rul_hours
    else:
        out["RUL_measurements"] = series.rul_measurements
        out["RUL_seconds"] = series.rul_seconds
        out["RUL_minutes"] = series.rul_minutes
        out["RUL_hours"] = series.rul_hours
    return out


def attach_rul_to_dataset(
    df: pd.DataFrame,
    bearing_col: str = "bearing_id",
    measurement_interval_s: float = DEFAULT_MEASUREMENT_INTERVAL_S,
) -> pd.DataFrame:
    """Attach RUL targets per bearing without using RUL to alter features."""
    parts = []
    for bearing_id, g in df.groupby(bearing_col, sort=False):
        parts.append(attach_rul_to_bearing_frame(g, measurement_interval_s=measurement_interval_s))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values([bearing_col, "measurement_index"], kind="mergesort").reset_index(
        drop=True
    )
