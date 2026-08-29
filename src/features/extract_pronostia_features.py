"""Extract STEP-4 vibration features from PRONOSTIA Learning_set bearings.

Read-only with respect to ``data/raw/``. Writes feature tables and quality
reports under ``experiments/results/features/``.

Usage (repository root)::

    python -m src.features.extract_pronostia_features
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.vibration_features import (
    FEATURE_NAMES,
    compute_channel_features,
    prefix_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEARNING_ROOT = PROJECT_ROOT / "data" / "raw" / "PRONOSTIA" / "Learning_set"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results" / "features"
FEATURES_CSV = OUTPUT_DIR / "pronostia_learning_features.csv"
QUALITY_JSON = OUTPUT_DIR / "feature_quality_report.json"

LEARNING_BEARINGS = (
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",
    "Bearing3_1",
    "Bearing3_2",
)

# Challenge specification (PRONOSTIA / IEEE PHM 2012)
SAMPLING_FREQUENCY_HZ = 25600.0
SAMPLES_PER_FILE = 2560
MEASUREMENT_INTERVAL_S = 10.0

ACC_RE = re.compile(r"^acc_(\d+)\.csv$", re.IGNORECASE)

FEATURE_COLUMNS = [
    "bearing_id",
    "measurement_index",
    "elapsed_seconds",
    "original_file_name",
    *[f"horizontal_{n}" for n in FEATURE_NAMES],
    *[f"vertical_{n}" for n in FEATURE_NAMES],
]


@dataclass
class FileIssue:
    bearing_id: str
    file_name: str
    issue_type: str
    detail: str


@dataclass
class BearingQuality:
    bearing_id: str
    expected_present: bool
    n_acc_files_found: int = 0
    n_measurements_processed: int = 0
    n_failed_files: int = 0
    measurement_index_min: int | None = None
    measurement_index_max: int | None = None
    missing_indices: list[int] = field(default_factory=list)
    issues: list[dict[str, str]] = field(default_factory=list)
    success: bool = False


def parse_acc_index(path: Path) -> int | None:
    m = ACC_RE.match(path.name)
    if not m:
        return None
    return int(m.group(1))


def list_acc_files_sorted(bearing_dir: Path) -> list[tuple[int, Path]]:
    """List acceleration files sorted by measurement index (not filesystem order)."""
    items: list[tuple[int, Path]] = []
    for path in bearing_dir.iterdir():
        if not path.is_file():
            continue
        idx = parse_acc_index(path)
        if idx is None:
            continue
        items.append((idx, path))
    items.sort(key=lambda t: t[0])
    return items


def load_acceleration_csv(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load one PRONOSTIA acceleration CSV.

    Expected columns (no header):
        hour, minute, second, microsecond, horizontal, vertical

    Returns
    -------
    horizontal, vertical, meta
    """
    meta: dict[str, Any] = {"n_rows": 0, "n_cols_mode": None, "timestamp_first": None}
    rows: list[list[float]] = []
    col_counts: dict[int, int] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError("empty file")
        
        # Detect delimiter
        delim = ","
        if ";" in first_line:
            delim = ";"
        elif "\t" in first_line:
            delim = "\t"
        
        handle.seek(0)
        reader = csv.reader(handle, delimiter=delim)
        for row in reader:
            if not row:
                continue
            # strip empties from trailing commas
            cells = [c.strip() for c in row if c.strip() != ""]
            n = len(cells)
            col_counts[n] = col_counts.get(n, 0) + 1
            if n < 6:
                raise ValueError(f"expected >=6 columns, got {n}")
            try:
                values = [float(cells[i]) for i in range(6)]
            except ValueError as exc:
                raise ValueError(f"non-numeric values: {exc}") from exc
            rows.append(values)

    if not rows:
        raise ValueError("empty file")

    meta["n_rows"] = len(rows)
    meta["n_cols_mode"] = max(col_counts, key=col_counts.get)  # type: ignore[arg-type]
    if meta["n_cols_mode"] != 6 and any(k != 6 for k in col_counts):
        # tolerate only if all usable rows are 6-col
        if not all(k == 6 for k in col_counts):
            raise ValueError(f"unexpected column counts: {col_counts}")

    arr = np.asarray(rows, dtype=np.float64)
    meta["timestamp_first"] = {
        "hour": float(arr[0, 0]),
        "minute": float(arr[0, 1]),
        "second": float(arr[0, 2]),
        "microsecond": float(arr[0, 3]),
    }
    horizontal = arr[:, 4]
    vertical = arr[:, 5]
    return horizontal, vertical, meta


def extract_bearing_features(
    bearing_id: str,
    bearing_dir: Path,
) -> tuple[list[dict[str, Any]], BearingQuality]:
    quality = BearingQuality(bearing_id=bearing_id, expected_present=True)
    if not bearing_dir.is_dir():
        quality.expected_present = False
        quality.issues.append(
            {
                "bearing_id": bearing_id,
                "file_name": "",
                "issue_type": "missing_bearing_directory",
                "detail": str(bearing_dir),
            }
        )
        return [], quality

    acc_files = list_acc_files_sorted(bearing_dir)
    quality.n_acc_files_found = len(acc_files)
    if not acc_files:
        quality.issues.append(
            {
                "bearing_id": bearing_id,
                "file_name": "",
                "issue_type": "no_acc_files",
                "detail": "no acc_*.csv files found",
            }
        )
        return [], quality

    indices = [idx for idx, _ in acc_files]
    quality.measurement_index_min = indices[0]
    quality.measurement_index_max = indices[-1]
    expected = set(range(indices[0], indices[-1] + 1))
    missing = sorted(expected - set(indices))
    quality.missing_indices = missing
    if missing:
        quality.issues.append(
            {
                "bearing_id": bearing_id,
                "file_name": "",
                "issue_type": "missing_measurement_indices",
                "detail": f"{len(missing)} gaps between {indices[0]} and {indices[-1]}",
            }
        )

    # duplicate index detection
    seen: dict[int, str] = {}
    for idx, path in acc_files:
        if idx in seen:
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "duplicate_measurement_index",
                    "detail": f"index {idx} also in {seen[idx]}",
                }
            )
        else:
            seen[idx] = path.name

    rows: list[dict[str, Any]] = []
    prev_idx: int | None = None
    for idx, path in acc_files:
        if prev_idx is not None and idx < prev_idx:
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "out_of_order_after_sort",
                    "detail": f"index {idx} after {prev_idx}",
                }
            )
        prev_idx = idx

        try:
            horiz, vert, meta = load_acceleration_csv(path)
        except Exception as exc:  # noqa: BLE001 - record and continue
            quality.n_failed_files += 1
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "unreadable_or_malformed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        if meta["n_rows"] != SAMPLES_PER_FILE:
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "unexpected_signal_length",
                    "detail": f"rows={meta['n_rows']} expected={SAMPLES_PER_FILE}",
                }
            )

        try:
            h_feats = prefix_features(compute_channel_features(horiz), "horizontal_")
            v_feats = prefix_features(compute_channel_features(vert), "vertical_")
        except Exception as exc:  # noqa: BLE001
            quality.n_failed_files += 1
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "feature_computation_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        row: dict[str, Any] = {
            "bearing_id": bearing_id,
            "measurement_index": idx,
            "elapsed_seconds": float((idx - 1) * MEASUREMENT_INTERVAL_S),
            "original_file_name": path.name,
        }
        row.update(h_feats)
        row.update(v_feats)

        # per-row quality flags (recorded at table level later)
        for key, value in list(row.items()):
            if key in ("bearing_id", "measurement_index", "elapsed_seconds", "original_file_name"):
                continue
            if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
                quality.issues.append(
                    {
                        "bearing_id": bearing_id,
                        "file_name": path.name,
                        "issue_type": "nan_or_inf_feature",
                        "detail": f"{key}={value}",
                    }
                )

        if row["horizontal_rms"] == 0.0 or row["vertical_rms"] == 0.0:
            quality.issues.append(
                {
                    "bearing_id": bearing_id,
                    "file_name": path.name,
                    "issue_type": "zero_rms",
                    "detail": (
                        f"h_rms={row['horizontal_rms']} v_rms={row['vertical_rms']}"
                    ),
                }
            )

        for ch in ("horizontal", "vertical"):
            cf = row[f"{ch}_crest_factor"]
            if isinstance(cf, float) and not math.isnan(cf) and cf < 0:
                quality.issues.append(
                    {
                        "bearing_id": bearing_id,
                        "file_name": path.name,
                        "issue_type": "impossible_crest_factor",
                        "detail": f"{ch}_crest_factor={cf}",
                    }
                )

        rows.append(row)
        quality.n_measurements_processed += 1

    quality.success = (
        quality.expected_present
        and quality.n_measurements_processed > 0
        and quality.n_failed_files == 0
        and not any(
            i["issue_type"] in {"unreadable_or_malformed", "feature_computation_failed"}
            for i in quality.issues
        )
    )
    # Allow success with non-fatal issues (length warnings, etc.) if all files processed
    if quality.n_failed_files == 0 and quality.n_measurements_processed == quality.n_acc_files_found:
        quality.success = True

    return rows, quality


def build_quality_report(
    all_rows: list[dict[str, Any]],
    bearing_qualities: list[BearingQuality],
) -> dict[str, Any]:
    df = pd.DataFrame(all_rows) if all_rows else pd.DataFrame(columns=FEATURE_COLUMNS)
    feature_cols = [c for c in FEATURE_COLUMNS if c not in {
        "bearing_id", "measurement_index", "elapsed_seconds", "original_file_name"
    }]

    nan_counts = {}
    inf_counts = {}
    for col in feature_cols:
        if col in df.columns and len(df):
            s = pd.to_numeric(df[col], errors="coerce")
            nan_counts[col] = int(s.isna().sum())
            vals = s.to_numpy(dtype=float)
            inf_counts[col] = int(np.isinf(vals).sum())
        else:
            nan_counts[col] = 0
            inf_counts[col] = 0

    zero_rms_rows = 0
    if len(df):
        zero_rms_rows = int(
            ((df.get("horizontal_rms", 0) == 0) | (df.get("vertical_rms", 0) == 0)).sum()
        )

    dup_file = []
    if len(df):
        d = df.duplicated(subset=["bearing_id", "original_file_name"], keep=False)
        if d.any():
            dup_file = (
                df.loc[d, ["bearing_id", "original_file_name"]]
                .astype(str)
                .agg("/".join, axis=1)
                .unique()
                .tolist()
            )

    dup_idx = []
    if len(df):
        d = df.duplicated(subset=["bearing_id", "measurement_index"], keep=False)
        if d.any():
            dup_idx = (
                df.loc[d, ["bearing_id", "measurement_index"]]
                .astype(str)
                .agg("/".join, axis=1)
                .unique()
                .tolist()
            )

    order_ok = True
    order_issues: list[str] = []
    if len(df):
        for bid, g in df.groupby("bearing_id", sort=False):
            idx = g["measurement_index"].to_numpy()
            if not np.all(idx[1:] >= idx[:-1]):
                order_ok = False
                order_issues.append(str(bid))

    issues_flat: list[dict[str, str]] = []
    for bq in bearing_qualities:
        issues_flat.extend(bq.issues)

    issue_type_counts: dict[str, int] = {}
    for issue in issues_flat:
        t = issue["issue_type"]
        issue_type_counts[t] = issue_type_counts.get(t, 0) + 1

    report = {
        "dataset": "PRONOSTIA Learning_set",
        "learning_root": str(LEARNING_ROOT.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sampling_frequency_hz": SAMPLING_FREQUENCY_HZ,
        "samples_per_file_expected": SAMPLES_PER_FILE,
        "measurement_interval_s": MEASUREMENT_INTERVAL_S,
        "ordering_rule": (
            "Files sorted by integer index in filename acc_XXXXX.csv "
            "(not filesystem order). elapsed_seconds=(index-1)*10."
        ),
        "bearings_expected": list(LEARNING_BEARINGS),
        "bearings": [asdict(bq) for bq in bearing_qualities],
        "all_bearings_successful": all(bq.success for bq in bearing_qualities),
        "total_feature_rows": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
        "nan_counts_by_feature": nan_counts,
        "inf_counts_by_feature": inf_counts,
        "total_nan_values": int(sum(nan_counts.values())),
        "total_inf_values": int(sum(inf_counts.values())),
        "zero_rms_rows": zero_rms_rows,
        "duplicate_filenames": dup_file,
        "duplicate_measurement_indices": dup_idx,
        "chronological_order_ok": order_ok,
        "out_of_order_bearings": order_issues,
        "issue_type_counts": issue_type_counts,
        "n_issues_recorded": len(issues_flat),
        "invalid_or_failed_files": [
            i
            for i in issues_flat
            if i["issue_type"]
            in {
                "unreadable_or_malformed",
                "feature_computation_failed",
                "no_acc_files",
                "missing_bearing_directory",
            }
        ],
    }
    return report


def run_extraction() -> tuple[pd.DataFrame, dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    qualities: list[BearingQuality] = []

    print("STEP 4 feature extraction — PRONOSTIA Learning_set only")
    print(f"  root: {LEARNING_ROOT}")

    for bearing_id in LEARNING_BEARINGS:
        bearing_dir = LEARNING_ROOT / bearing_id
        print(f"  processing {bearing_id} ...", flush=True)
        rows, quality = extract_bearing_features(bearing_id, bearing_dir)
        qualities.append(quality)
        all_rows.extend(rows)
        print(
            f"    processed={quality.n_measurements_processed}/"
            f"{quality.n_acc_files_found} failed={quality.n_failed_files} "
            f"success={quality.success}",
            flush=True,
        )

    df = pd.DataFrame(all_rows, columns=FEATURE_COLUMNS)
    # enforce chronological order within bearing (already sorted during extraction)
    if len(df):
        df = df.sort_values(["bearing_id", "measurement_index"], kind="mergesort").reset_index(
            drop=True
        )

    df.to_csv(FEATURES_CSV, index=False)
    report = build_quality_report(all_rows, qualities)
    QUALITY_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {FEATURES_CSV.relative_to(PROJECT_ROOT)} rows={len(df)}")
    print(f"Wrote {QUALITY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"all_bearings_successful={report['all_bearings_successful']}")
    return df, report


def main() -> int:
    if not LEARNING_ROOT.is_dir():
        print(f"ERROR: Learning_set not found: {LEARNING_ROOT}", file=sys.stderr)
        return 1
    run_extraction()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
