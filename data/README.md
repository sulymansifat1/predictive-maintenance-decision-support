# Data Directory

This directory holds datasets used by the project. **No fabricated dataset characteristics or labels are documented here.**

## Layout

| Path | Purpose |
|------|---------|
| `raw/` | Original vibration signals and any accompanying metadata as obtained from the source |
| `processed/` | Outputs of cleaning, segmentation, feature extraction, or train/validation/test splits |

## Placement Guidelines

1. Place source files under `data/raw/` without modifying the original content.
2. Write all derived artifacts under `data/processed/`.
3. Record provenance (source URL, citation, download date, license) when a dataset is added.
4. Do **not** commit large binary data files; both `raw/` and `processed/` are gitignored except for `.gitkeep` placeholders.

## Status

Registered raw datasets:

| Path | Role |
|------|------|
| `raw/PRONOSTIA/` | Primary **run-to-failure / RUL** dataset (IEEE PHM 2012 / FEMTO / PRONOSTIA). See `raw/PRONOSTIA/README.md`. |
| `raw/PU/` | Complementary **fault-condition** dataset (Paderborn University style). Must not be modified by PRONOSTIA workflows. |

Do not invent dataset characteristics beyond what is documented in each dataset README and audit outputs under `experiments/results/data_audit/`.
