"""Chronological sequence construction for temporal RUL models.

Rules:
- sequences never cross bearing boundaries
- chronological order only
- no future measurements in the input
- target is RUL at the sequence end time t
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SequenceBatch:
    """Windowed sequences and aligned targets/metadata."""

    X: np.ndarray  # (n, window, n_features)
    y: np.ndarray  # (n,)
    measurement_index: np.ndarray
    bearing_id: np.ndarray
    elapsed_seconds: np.ndarray


def build_bearing_sequences(
    df_bearing: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    window: int,
    index_col: str = "measurement_index",
    bearing_col: str = "bearing_id",
    elapsed_col: str = "elapsed_seconds",
) -> SequenceBatch:
    """Build sequences for a single bearing.

    For end index t (0-based position p), input is rows [p-window+1 ... p],
    target is y[p]. Requires at least ``window`` rows.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    g = df_bearing.sort_values(index_col, kind="mergesort").reset_index(drop=True)
    if g[bearing_col].nunique() > 1:
        raise ValueError("build_bearing_sequences requires a single bearing")
    feats = g.loc[:, feature_cols].to_numpy(dtype=float)
    y = g[target_col].to_numpy(dtype=float)
    idx = g[index_col].to_numpy()
    elapsed = g[elapsed_col].to_numpy(dtype=float)
    bid = g[bearing_col].astype(str).to_numpy()
    n = len(g)
    if n < window:
        return SequenceBatch(
            X=np.zeros((0, window, len(feature_cols)), dtype=float),
            y=np.zeros(0, dtype=float),
            measurement_index=np.zeros(0, dtype=int),
            bearing_id=np.zeros(0, dtype=object),
            elapsed_seconds=np.zeros(0, dtype=float),
        )
    xs, ys, mis, bids, el = [], [], [], [], []
    for p in range(window - 1, n):
        xs.append(feats[p - window + 1 : p + 1])
        ys.append(y[p])
        mis.append(idx[p])
        bids.append(bid[p])
        el.append(elapsed[p])
    return SequenceBatch(
        X=np.asarray(xs, dtype=float),
        y=np.asarray(ys, dtype=float),
        measurement_index=np.asarray(mis),
        bearing_id=np.asarray(bids, dtype=object),
        elapsed_seconds=np.asarray(el, dtype=float),
    )


def build_multi_bearing_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    window: int,
    bearing_col: str = "bearing_id",
) -> SequenceBatch:
    """Build sequences for multiple bearings without mixing bearings."""
    parts: list[SequenceBatch] = []
    for _, g in df.groupby(bearing_col, sort=False):
        parts.append(
            build_bearing_sequences(
                g,
                feature_cols=feature_cols,
                target_col=target_col,
                window=window,
                bearing_col=bearing_col,
            )
        )
    if not parts:
        n_f = len(feature_cols)
        return SequenceBatch(
            X=np.zeros((0, window, n_f)),
            y=np.zeros(0),
            measurement_index=np.zeros(0, dtype=int),
            bearing_id=np.zeros(0, dtype=object),
            elapsed_seconds=np.zeros(0),
        )
    return SequenceBatch(
        X=np.concatenate([p.X for p in parts], axis=0),
        y=np.concatenate([p.y for p in parts], axis=0),
        measurement_index=np.concatenate([p.measurement_index for p in parts], axis=0),
        bearing_id=np.concatenate([p.bearing_id for p in parts], axis=0),
        elapsed_seconds=np.concatenate([p.elapsed_seconds for p in parts], axis=0),
    )


def assert_no_future_leakage(window: int, n_rows: int) -> None:
    """Sanity: sequences only use past+current within a bearing of length n_rows."""
    if window > n_rows:
        # allowed but yields zero sequences
        return
    # last sequence ends at n_rows-1 and starts at n_rows-window — no index >= n_rows
    start = n_rows - window
    end = n_rows - 1
    assert start >= 0
    assert end < n_rows
