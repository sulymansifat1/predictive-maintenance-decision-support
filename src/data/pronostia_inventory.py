"""Inspect the raw PRONOSTIA / IEEE PHM 2012 dataset without modifying it.

Usage (from repository root)::

    python -m src.data.pronostia_inventory

Writes audit artifacts under ``experiments/results/data_audit/``:
  - pronostia_inventory.csv
  - pronostia_summary.json
  - pronostia_audit.md

Never modifies files under ``data/raw/``.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "PRONOSTIA"
AUDIT_DIR = PROJECT_ROOT / "experiments" / "results" / "data_audit"

EXPECTED_GROUPS = ("Learning_set", "Test_set", "Full_Test_Set")
EXPECTED_LEARNING = (
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",
    "Bearing3_1",
    "Bearing3_2",
)
EXPECTED_TEST = (
    "Bearing1_3",
    "Bearing1_4",
    "Bearing1_5",
    "Bearing1_6",
    "Bearing1_7",
    "Bearing2_3",
    "Bearing2_4",
    "Bearing2_5",
    "Bearing2_6",
    "Bearing2_7",
    "Bearing3_3",
)

# Challenge operating conditions (condition id -> description)
OPERATING_CONDITIONS = {
    1: {"speed_rpm": 1800, "load_N": 4000},
    2: {"speed_rpm": 1650, "load_N": 4200},
    3: {"speed_rpm": 1500, "load_N": 5000},
}

ACC_NAME_RE = re.compile(r"^acc_(\d+)\.csv$", re.IGNORECASE)
TEMP_NAME_RE = re.compile(r"^temp_(\d+)\.csv$", re.IGNORECASE)
BEARING_RE = re.compile(r"^Bearing(\d+)_(\d+)$", re.IGNORECASE)

# Challenge specification (documented; verified against representative files)
DOCUMENTED_VIBRATION_FS_HZ = 25600.0
DOCUMENTED_SAMPLES_PER_ACC_FILE = 2560
DOCUMENTED_MEASUREMENT_INTERVAL_S = 10.0


@dataclass
class FileProbe:
    path: str
    kind: str
    n_rows: int | None
    n_cols: int | None
    sample_first_row: list[str] | None
    error: str | None = None


@dataclass
class BearingInventory:
    group: str
    bearing: str
    condition_id: int | None
    n_files_total: int = 0
    n_acc_files: int = 0
    n_temp_files: int = 0
    n_other_files: int = 0
    other_file_names: list[str] = field(default_factory=list)
    acc_index_min: int | None = None
    acc_index_max: int | None = None
    acc_indices_missing: list[int] = field(default_factory=list)
    temp_index_min: int | None = None
    temp_index_max: int | None = None
    bytes_total: int = 0
    acc_row_counts: Counter = field(default_factory=Counter)
    acc_col_counts: Counter = field(default_factory=Counter)
    temp_row_counts: Counter = field(default_factory=Counter)
    temp_col_counts: Counter = field(default_factory=Counter)
    malformed_files: list[str] = field(default_factory=list)
    duplicate_basenames: list[str] = field(default_factory=list)
    sample_acc_probe: dict[str, Any] | None = None
    sample_temp_probe: dict[str, Any] | None = None
    reaches_failure_estimate: str = "unknown"
    notes: list[str] = field(default_factory=list)


def condition_from_bearing(name: str) -> int | None:
    m = BEARING_RE.match(name)
    if not m:
        return None
    return int(m.group(1))


def iter_csv_rows(path: Path) -> Iterator[list[str]]:
    """Stream CSV rows without loading the whole file into memory."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if row:
                yield row


def probe_csv(path: Path, max_preview_rows: int = 1) -> FileProbe:
    rel = str(path.relative_to(RAW_ROOT)).replace("\\", "/")
    kind = "acc" if ACC_NAME_RE.match(path.name) else (
        "temp" if TEMP_NAME_RE.match(path.name) else "other"
    )
    n_rows = 0
    n_cols: int | None = None
    first: list[str] | None = None
    try:
        for row in iter_csv_rows(path):
            n_rows += 1
            if first is None:
                first = row
                n_cols = len(row)
            elif n_cols is not None and len(row) != n_cols:
                # allow trailing empty differences; still flag later if severe
                pass
            # streaming full count; no early break (files are small ~2560 rows)
        if n_rows == 0:
            return FileProbe(rel, kind, 0, None, None, error="empty_file")
        return FileProbe(rel, kind, n_rows, n_cols, first[:8] if first else None)
    except Exception as exc:  # noqa: BLE001 - inventory must continue
        return FileProbe(rel, kind, None, None, None, error=f"{type(exc).__name__}: {exc}")


def list_bearing_files(bearing_dir: Path) -> list[Path]:
    return sorted(p for p in bearing_dir.iterdir() if p.is_file())


def inventory_bearing(group: str, bearing_dir: Path) -> BearingInventory:
    bearing = bearing_dir.name
    inv = BearingInventory(
        group=group,
        bearing=bearing,
        condition_id=condition_from_bearing(bearing),
    )

    files = list_bearing_files(bearing_dir)
    inv.n_files_total = len(files)
    inv.bytes_total = sum(p.stat().st_size for p in files)

    basename_counts = Counter(p.name.lower() for p in files)
    inv.duplicate_basenames = sorted([n for n, c in basename_counts.items() if c > 1])

    acc_indices: list[int] = []
    temp_indices: list[int] = []
    acc_paths: list[Path] = []
    temp_paths: list[Path] = []

    for path in files:
        am = ACC_NAME_RE.match(path.name)
        tm = TEMP_NAME_RE.match(path.name)
        if am:
            inv.n_acc_files += 1
            acc_indices.append(int(am.group(1)))
            acc_paths.append(path)
        elif tm:
            inv.n_temp_files += 1
            temp_indices.append(int(tm.group(1)))
            temp_paths.append(path)
        else:
            inv.n_other_files += 1
            inv.other_file_names.append(path.name)

    if acc_indices:
        acc_indices_sorted = sorted(acc_indices)
        inv.acc_index_min = acc_indices_sorted[0]
        inv.acc_index_max = acc_indices_sorted[-1]
        expected = set(range(inv.acc_index_min, inv.acc_index_max + 1))
        missing = sorted(expected - set(acc_indices))
        # Cap huge missing lists in summary objects; full list still useful if small
        inv.acc_indices_missing = missing if len(missing) <= 50 else missing[:50]
        if missing:
            inv.notes.append(
                f"acc index gaps: {len(missing)} missing between "
                f"{inv.acc_index_min} and {inv.acc_index_max}"
            )

    if temp_indices:
        temp_indices_sorted = sorted(temp_indices)
        inv.temp_index_min = temp_indices_sorted[0]
        inv.temp_index_max = temp_indices_sorted[-1]

    # Probe representative files only (first, middle, last) + stream row counts
    # for a bounded sample set to avoid loading entire dataset.
    def sample_paths(paths: list[Path]) -> list[Path]:
        if not paths:
            return []
        if len(paths) == 1:
            return paths
        mid = len(paths) // 2
        picks = [paths[0], paths[mid], paths[-1]]
        # unique preserve order
        seen: set[Path] = set()
        out: list[Path] = []
        for p in picks:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    for path in sample_paths(acc_paths):
        probe = probe_csv(path)
        if probe.error:
            inv.malformed_files.append(f"{probe.path}: {probe.error}")
        else:
            inv.acc_row_counts[probe.n_rows] += 1
            inv.acc_col_counts[probe.n_cols] += 1
            if inv.sample_acc_probe is None:
                inv.sample_acc_probe = asdict(probe)

    for path in sample_paths(temp_paths):
        probe = probe_csv(path)
        if probe.error:
            inv.malformed_files.append(f"{probe.path}: {probe.error}")
        else:
            inv.temp_row_counts[probe.n_rows] += 1
            inv.temp_col_counts[probe.n_cols] += 1
            if inv.sample_temp_probe is None:
                inv.sample_temp_probe = asdict(probe)

    # Additional lightweight integrity: spot-check up to 5 evenly spaced acc files for row count
    if acc_paths:
        step = max(1, len(acc_paths) // 5)
        for path in acc_paths[::step][:5]:
            if path in sample_paths(acc_paths):
                continue
            probe = probe_csv(path)
            if probe.error:
                inv.malformed_files.append(f"{probe.path}: {probe.error}")
            else:
                inv.acc_row_counts[probe.n_rows] += 1
                inv.acc_col_counts[probe.n_cols] += 1
                if probe.n_rows != DOCUMENTED_SAMPLES_PER_ACC_FILE:
                    inv.notes.append(
                        f"unexpected acc rows in {path.name}: {probe.n_rows} "
                        f"(expected {DOCUMENTED_SAMPLES_PER_ACC_FILE})"
                    )

    return inv


def estimate_failure_status(
    inventories: list[BearingInventory],
) -> None:
    """Annotate whether each bearing appears complete vs truncated.

    Learning_set: documented complete RTF.
    Full_Test_Set: documented complete RTF for test bearings.
    Test_set: truncated relative to Full_Test_Set when counterpart exists.
    """
    full_acc = {
        inv.bearing: inv.n_acc_files
        for inv in inventories
        if inv.group == "Full_Test_Set"
    }
    for inv in inventories:
        if inv.group == "Learning_set":
            inv.reaches_failure_estimate = "yes_complete_rtf_learning"
            inv.notes.append("Learning_set: complete run-to-failure by challenge design")
        elif inv.group == "Full_Test_Set":
            inv.reaches_failure_estimate = "yes_complete_rtf_full_test"
            inv.notes.append("Full_Test_Set: complete trajectory counterpart of Test_set")
        elif inv.group == "Test_set":
            full_n = full_acc.get(inv.bearing)
            if full_n is None:
                inv.reaches_failure_estimate = "truncated_test_no_full_counterpart"
                inv.notes.append("No Full_Test_Set counterpart found for comparison")
            elif inv.n_acc_files < full_n:
                inv.reaches_failure_estimate = "no_truncated_vs_full_test_set"
                inv.notes.append(
                    f"Test_set acc files ({inv.n_acc_files}) < Full_Test_Set ({full_n})"
                )
            elif inv.n_acc_files == full_n:
                inv.reaches_failure_estimate = "same_length_as_full_test_set"
                inv.notes.append(
                    "Test_set length equals Full_Test_Set length in this copy "
                    "(unexpected for truncated challenge tests; verify manually)"
                )
            else:
                inv.reaches_failure_estimate = "longer_than_full_test_set"
                inv.notes.append(
                    f"Test_set acc files ({inv.n_acc_files}) > Full_Test_Set ({full_n})"
                )


def scan_dataset(root: Path = RAW_ROOT) -> dict[str, Any]:
    if not root.is_dir():
        raise FileNotFoundError(f"PRONOSTIA root not found: {root}")

    group_dirs = {p.name: p for p in root.iterdir() if p.is_dir()}
    missing_groups = [g for g in EXPECTED_GROUPS if g not in group_dirs]
    unexpected_top = sorted(
        n for n in group_dirs if n not in EXPECTED_GROUPS
    )

    inventories: list[BearingInventory] = []
    unexpected_bearings: list[str] = []

    for group in EXPECTED_GROUPS:
        gdir = group_dirs.get(group)
        if gdir is None:
            continue
        bearing_dirs = sorted(p for p in gdir.iterdir() if p.is_dir())
        expected = set(EXPECTED_LEARNING if group == "Learning_set" else EXPECTED_TEST)
        found = {p.name for p in bearing_dirs}
        for name in sorted(found - expected):
            unexpected_bearings.append(f"{group}/{name}")
        for bdir in bearing_dirs:
            print(f"  inventory {group}/{bdir.name} ...", flush=True)
            inventories.append(inventory_bearing(group, bdir))

    estimate_failure_status(inventories)

    # Duplicate file content hashes only for a tiny sample would be expensive;
    # report duplicate basenames within a bearing folder (already collected).
    total_files = sum(inv.n_files_total for inv in inventories)
    total_bytes = sum(inv.bytes_total for inv in inventories)

    # Cross-group composition
    by_group: dict[str, Any] = {}
    for group in EXPECTED_GROUPS:
        gins = [i for i in inventories if i.group == group]
        by_group[group] = {
            "n_bearings": len(gins),
            "bearings": [i.bearing for i in gins],
            "n_files": sum(i.n_files_total for i in gins),
            "n_acc_files": sum(i.n_acc_files for i in gins),
            "n_temp_files": sum(i.n_temp_files for i in gins),
            "bytes": sum(i.bytes_total for i in gins),
        }

    # File naming structure summary
    naming = {
        "acceleration_pattern": "acc_XXXXX.csv (1-based zero-padded index)",
        "temperature_pattern": "temp_XXXXX.csv (present only for some bearings)",
        "bearing_folder_pattern": "Bearing{condition}_{index}",
        "groups": list(EXPECTED_GROUPS),
    }

    # Signal format from probes
    acc_rows = Counter()
    acc_cols = Counter()
    temp_rows = Counter()
    temp_cols = Counter()
    for inv in inventories:
        acc_rows.update(inv.acc_row_counts)
        acc_cols.update(inv.acc_col_counts)
        temp_rows.update(inv.temp_row_counts)
        temp_cols.update(inv.temp_col_counts)

    channels = {
        "acceleration_columns_observed": {
            "count_modes": dict(acc_cols),
            "documented_meaning": [
                "hour",
                "minute",
                "second",
                "microsecond",
                "horizontal_acceleration",
                "vertical_acceleration",
            ],
        },
        "temperature_columns_observed": {
            "count_modes": dict(temp_cols),
            "documented_meaning": [
                "hour",
                "minute",
                "second",
                "subsecond_or_index",
                "temperature",
            ],
        },
    }

    missing_expected_bearings = []
    for group, expected in (
        ("Learning_set", EXPECTED_LEARNING),
        ("Test_set", EXPECTED_TEST),
        ("Full_Test_Set", EXPECTED_TEST),
    ):
        found = {i.bearing for i in inventories if i.group == group}
        for b in expected:
            if b not in found:
                missing_expected_bearings.append(f"{group}/{b}")

    malformed = []
    duplicates = []
    for inv in inventories:
        malformed.extend(inv.malformed_files)
        for dup in inv.duplicate_basenames:
            duplicates.append(f"{inv.group}/{inv.bearing}/{dup}")

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(root.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "download_source": {
            "name": "NASA PCoE FEMTO Bearing (IEEE PHM 2012 / PRONOSTIA)",
            "url": "https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip",
            "catalogue": (
                "https://www.nasa.gov/intelligent-systems-division/"
                "discovery-and-systems-health/pcoe/pcoe-data-set-repository/"
            ),
            "authority": "authoritative_public_archive_nasa_pcoe",
        },
        "totals": {
            "n_files": total_files,
            "n_bytes": total_bytes,
            "n_bytes_gb": round(total_bytes / (1024**3), 3),
            "n_bearings_unique": len({i.bearing for i in inventories}),
            "n_bearing_group_entries": len(inventories),
        },
        "groups": by_group,
        "missing_groups": missing_groups,
        "missing_expected_bearings": missing_expected_bearings,
        "unexpected_top_level": unexpected_top,
        "unexpected_bearings": unexpected_bearings,
        "naming": naming,
        "operating_conditions": OPERATING_CONDITIONS,
        "signal": {
            "documented_vibration_fs_hz": DOCUMENTED_VIBRATION_FS_HZ,
            "documented_samples_per_acc_file": DOCUMENTED_SAMPLES_PER_ACC_FILE,
            "documented_measurement_interval_s": DOCUMENTED_MEASUREMENT_INTERVAL_S,
            "observed_acc_row_count_modes": {str(k): v for k, v in acc_rows.items()},
            "observed_acc_col_count_modes": {str(k): v for k, v in acc_cols.items()},
            "observed_temp_row_count_modes": {str(k): v for k, v in temp_rows.items()},
            "observed_temp_col_count_modes": {str(k): v for k, v in temp_cols.items()},
            "channels": channels,
        },
        "sequence_ordering": {
            "scheme": "filename index acc_XXXXX.csv ascending",
            "timestamp_columns_present_in_acc": True,
            "measurement_interval_s_documented": DOCUMENTED_MEASUREMENT_INTERVAL_S,
        },
        "malformed_files": malformed,
        "duplicate_basenames": duplicates,
        "suitable_for_rul": True,
        "suitable_for_rul_rationale": (
            "Learning_set and Full_Test_Set provide complete run-to-failure "
            "vibration trajectories ordered in time; Test_set provides truncated "
            "challenge trajectories. Native RUL columns are not present and must "
            "be derived later from trajectory length / failure definition."
        ),
        "bearings": [
            {
                "group": inv.group,
                "bearing": inv.bearing,
                "condition_id": inv.condition_id,
                "n_files_total": inv.n_files_total,
                "n_acc_files": inv.n_acc_files,
                "n_temp_files": inv.n_temp_files,
                "n_other_files": inv.n_other_files,
                "acc_index_min": inv.acc_index_min,
                "acc_index_max": inv.acc_index_max,
                "n_acc_index_gaps_reported": len(inv.acc_indices_missing),
                "bytes_total": inv.bytes_total,
                "reaches_failure_estimate": inv.reaches_failure_estimate,
                "malformed_count": len(inv.malformed_files),
                "duplicate_basename_count": len(inv.duplicate_basenames),
                "acc_row_count_modes": {str(k): v for k, v in inv.acc_row_counts.items()},
                "acc_col_count_modes": {str(k): v for k, v in inv.acc_col_counts.items()},
                "temp_row_count_modes": {str(k): v for k, v in inv.temp_row_counts.items()},
                "temp_col_count_modes": {str(k): v for k, v in inv.temp_col_counts.items()},
                "sample_acc_probe": inv.sample_acc_probe,
                "sample_temp_probe": inv.sample_temp_probe,
                "notes": inv.notes,
            }
            for inv in inventories
        ],
    }
    return summary


def write_csv(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group",
        "bearing",
        "condition_id",
        "n_files_total",
        "n_acc_files",
        "n_temp_files",
        "n_other_files",
        "acc_index_min",
        "acc_index_max",
        "n_acc_index_gaps_reported",
        "bytes_total",
        "reaches_failure_estimate",
        "malformed_count",
        "duplicate_basename_count",
        "acc_row_count_modes",
        "temp_row_count_modes",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary["bearings"]:
            writer.writerow(
                {
                    "group": row["group"],
                    "bearing": row["bearing"],
                    "condition_id": row["condition_id"],
                    "n_files_total": row["n_files_total"],
                    "n_acc_files": row["n_acc_files"],
                    "n_temp_files": row["n_temp_files"],
                    "n_other_files": row["n_other_files"],
                    "acc_index_min": row["acc_index_min"],
                    "acc_index_max": row["acc_index_max"],
                    "n_acc_index_gaps_reported": row["n_acc_index_gaps_reported"],
                    "bytes_total": row["bytes_total"],
                    "reaches_failure_estimate": row["reaches_failure_estimate"],
                    "malformed_count": row["malformed_count"],
                    "duplicate_basename_count": row["duplicate_basename_count"],
                    "acc_row_count_modes": json.dumps(row["acc_row_count_modes"]),
                    "temp_row_count_modes": json.dumps(row["temp_row_count_modes"]),
                    "notes": " | ".join(row["notes"]),
                }
            )


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = summary["totals"]
    lines: list[str] = []
    lines.append("# PRONOSTIA Raw Dataset Audit")
    lines.append("")
    lines.append(f"Generated (UTC): `{summary['generated_at_utc']}`")
    lines.append("")
    lines.append("## Source")
    lines.append("")
    ds = summary["download_source"]
    lines.append(f"- **Name:** {ds['name']}")
    lines.append(f"- **URL:** {ds['url']}")
    lines.append(f"- **Authority:** {ds['authority']}")
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    lines.append(f"- **Files:** {t['n_files']}")
    lines.append(f"- **Size:** {t['n_bytes']} bytes ({t['n_bytes_gb']} GiB)")
    lines.append(f"- **Unique bearings:** {t['n_bearings_unique']}")
    lines.append(f"- **Bearing×group entries:** {t['n_bearing_group_entries']}")
    lines.append("")
    lines.append("## Group composition")
    lines.append("")
    lines.append("| Group | Bearings | Files | Acc files | Temp files | Bytes |")
    lines.append("|-------|----------|-------|-----------|------------|-------|")
    for group, info in summary["groups"].items():
        lines.append(
            f"| {group} | {info['n_bearings']} ({', '.join(info['bearings'])}) | "
            f"{info['n_files']} | {info['n_acc_files']} | {info['n_temp_files']} | "
            f"{info['bytes']} |"
        )
    lines.append("")
    lines.append("## Measurements per bearing (acceleration files)")
    lines.append("")
    lines.append("| Group | Bearing | Cond | Acc | Temp | Acc idx range | Failure status |")
    lines.append("|-------|---------|------|-----|------|---------------|----------------|")
    for row in summary["bearings"]:
        lines.append(
            f"| {row['group']} | {row['bearing']} | {row['condition_id']} | "
            f"{row['n_acc_files']} | {row['n_temp_files']} | "
            f"{row['acc_index_min']}–{row['acc_index_max']} | "
            f"{row['reaches_failure_estimate']} |"
        )
    lines.append("")
    lines.append("## Signal format")
    lines.append("")
    sig = summary["signal"]
    lines.append(f"- Documented vibration Fs: **{sig['documented_vibration_fs_hz']} Hz**")
    lines.append(
        f"- Documented samples per acc file: **{sig['documented_samples_per_acc_file']}**"
    )
    lines.append(
        f"- Documented measurement interval: **{sig['documented_measurement_interval_s']} s**"
    )
    lines.append(
        f"- Observed acc row-count modes: `{sig['observed_acc_row_count_modes']}`"
    )
    lines.append(
        f"- Observed acc col-count modes: `{sig['observed_acc_col_count_modes']}`"
    )
    lines.append(
        f"- Observed temp row-count modes: `{sig['observed_temp_row_count_modes']}`"
    )
    lines.append("")
    lines.append("## Issues")
    lines.append("")
    lines.append(f"- Missing groups: {summary['missing_groups'] or 'none'}")
    lines.append(
        f"- Missing expected bearings: {summary['missing_expected_bearings'] or 'none'}"
    )
    lines.append(
        f"- Unexpected top-level entries: {summary['unexpected_top_level'] or 'none'}"
    )
    lines.append(
        f"- Unexpected bearings: {summary['unexpected_bearings'] or 'none'}"
    )
    lines.append(f"- Malformed files: {summary['malformed_files'] or 'none'}")
    lines.append(f"- Duplicate basenames: {summary['duplicate_basenames'] or 'none'}")
    lines.append("")
    lines.append("## RUL suitability")
    lines.append("")
    lines.append(f"- **Suitable for RUL estimation:** {summary['suitable_for_rul']}")
    lines.append(f"- {summary['suitable_for_rul_rationale']}")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This audit does **not** create RUL labels.")
    lines.append("- This audit does **not** modify raw files.")
    lines.append("- PU dataset under `data/raw/PU/` is out of scope for this script.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    print("PRONOSTIA inventory (read-only)")
    print(f"  raw root: {RAW_ROOT}")
    if not RAW_ROOT.is_dir():
        print("ERROR: data/raw/PRONOSTIA not found", file=sys.stderr)
        return 1

    print("Scanning (streaming probes; not loading full dataset)...")
    summary = scan_dataset(RAW_ROOT)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = AUDIT_DIR / "pronostia_inventory.csv"
    json_path = AUDIT_DIR / "pronostia_summary.json"
    md_path = AUDIT_DIR / "pronostia_audit.md"

    write_csv(summary, csv_path)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, md_path)

    print()
    print("=== SUMMARY ===")
    print(f"files           : {summary['totals']['n_files']}")
    print(f"size_bytes      : {summary['totals']['n_bytes']}")
    print(f"size_GiB        : {summary['totals']['n_bytes_gb']}")
    print(f"unique_bearings : {summary['totals']['n_bearings_unique']}")
    for group, info in summary["groups"].items():
        print(
            f"  {group}: bearings={info['n_bearings']} "
            f"files={info['n_files']} acc={info['n_acc_files']} temp={info['n_temp_files']}"
        )
    print(f"malformed       : {len(summary['malformed_files'])}")
    print(f"missing_bearings: {summary['missing_expected_bearings'] or 'none'}")
    print(f"suitable_for_RUL: {summary['suitable_for_rul']}")
    print()
    print("Wrote:")
    print(f"  {csv_path.relative_to(PROJECT_ROOT)}")
    print(f"  {json_path.relative_to(PROJECT_ROOT)}")
    print(f"  {md_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
