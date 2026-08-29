# PRONOSTIA Raw Dataset Audit

Generated (UTC): `2026-08-14T16:44:09.848196+00:00`

## Source

- **Name:** NASA PCoE FEMTO Bearing (IEEE PHM 2012 / PRONOSTIA)
- **URL:** https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip
- **Authority:** authoritative_public_archive_nasa_pcoe

## Totals

- **Files:** 43592
- **Size:** 3182847328 bytes (2.964 GiB)
- **Unique bearings:** 17
- **Bearing×group entries:** 28

## Group composition

| Group | Bearings | Files | Acc files | Temp files | Bytes |
|-------|----------|-------|-----------|------------|-------|
| Learning_set | 6 (Bearing1_1, Bearing1_2, Bearing2_1, Bearing2_2, Bearing3_1, Bearing3_2) | 8384 | 7534 | 850 | 601742616 |
| Test_set | 11 (Bearing1_3, Bearing1_4, Bearing1_5, Bearing1_6, Bearing1_7, Bearing2_3, Bearing2_4, Bearing2_5, Bearing2_6, Bearing2_7, Bearing3_3) | 15685 | 13959 | 1726 | 1152298641 |
| Full_Test_Set | 11 (Bearing1_3, Bearing1_4, Bearing1_5, Bearing1_6, Bearing1_7, Bearing2_3, Bearing2_4, Bearing2_5, Bearing2_6, Bearing2_7, Bearing3_3) | 19523 | 17355 | 2168 | 1428806071 |

## Measurements per bearing (acceleration files)

| Group | Bearing | Cond | Acc | Temp | Acc idx range | Failure status |
|-------|---------|------|-----|------|---------------|----------------|
| Learning_set | Bearing1_1 | 1 | 2803 | 466 | 1–2803 | yes_complete_rtf_learning |
| Learning_set | Bearing1_2 | 1 | 871 | 144 | 1–871 | yes_complete_rtf_learning |
| Learning_set | Bearing2_1 | 2 | 911 | 151 | 1–911 | yes_complete_rtf_learning |
| Learning_set | Bearing2_2 | 2 | 797 | 0 | 1–797 | yes_complete_rtf_learning |
| Learning_set | Bearing3_1 | 3 | 515 | 89 | 1–515 | yes_complete_rtf_learning |
| Learning_set | Bearing3_2 | 3 | 1637 | 0 | 1–1637 | yes_complete_rtf_learning |
| Test_set | Bearing1_3 | 1 | 1802 | 0 | 1–1802 | no_truncated_vs_full_test_set |
| Test_set | Bearing1_4 | 1 | 1139 | 188 | 1–1139 | no_truncated_vs_full_test_set |
| Test_set | Bearing1_5 | 1 | 2302 | 383 | 1–2302 | no_truncated_vs_full_test_set |
| Test_set | Bearing1_6 | 1 | 2302 | 383 | 1–2302 | no_truncated_vs_full_test_set |
| Test_set | Bearing1_7 | 1 | 1502 | 250 | 1–1502 | no_truncated_vs_full_test_set |
| Test_set | Bearing2_3 | 2 | 1202 | 0 | 1–1202 | no_truncated_vs_full_test_set |
| Test_set | Bearing2_4 | 2 | 612 | 101 | 1–612 | no_truncated_vs_full_test_set |
| Test_set | Bearing2_5 | 2 | 2002 | 335 | 1–2002 | no_truncated_vs_full_test_set |
| Test_set | Bearing2_6 | 2 | 572 | 0 | 1–572 | no_truncated_vs_full_test_set |
| Test_set | Bearing2_7 | 2 | 172 | 28 | 1–172 | no_truncated_vs_full_test_set |
| Test_set | Bearing3_3 | 3 | 352 | 58 | 1–352 | no_truncated_vs_full_test_set |
| Full_Test_Set | Bearing1_3 | 1 | 2375 | 0 | 1–2375 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing1_4 | 1 | 1428 | 237 | 1–1428 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing1_5 | 1 | 2463 | 410 | 1–2463 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing1_6 | 1 | 2448 | 408 | 1–2448 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing1_7 | 1 | 2259 | 376 | 1–2259 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing2_3 | 2 | 1955 | 0 | 1–1955 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing2_4 | 2 | 751 | 125 | 1–751 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing2_5 | 2 | 2311 | 386 | 1–2311 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing2_6 | 2 | 701 | 116 | 1–701 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing2_7 | 2 | 230 | 38 | 1–230 | yes_complete_rtf_full_test |
| Full_Test_Set | Bearing3_3 | 3 | 434 | 72 | 1–434 | yes_complete_rtf_full_test |

## Signal format

- Documented vibration Fs: **25600.0 Hz**
- Documented samples per acc file: **2560**
- Documented measurement interval: **10.0 s**
- Observed acc row-count modes: `{'2560': 196}`
- Observed acc col-count modes: `{'6': 189, '1': 7}`
- Observed temp row-count modes: `{'600': 40, '517': 1, '596': 1, '37': 1, '280': 1, '527': 1, '417': 1, '387': 1, '117': 2, '547': 1, '20': 2, '287': 1, '337': 1, '307': 1, '27': 1, '317': 1, '75': 1, '217': 1, '47': 1, '587': 1, '477': 1, '137': 1}`

## Issues

- Missing groups: none
- Missing expected bearings: none
- Unexpected top-level entries: none
- Unexpected bearings: none
- Malformed files: none
- Duplicate basenames: none

## RUL suitability

- **Suitable for RUL estimation:** True
- Learning_set and Full_Test_Set provide complete run-to-failure vibration trajectories ordered in time; Test_set provides truncated challenge trajectories. Native RUL columns are not present and must be derived later from trajectory length / failure definition.

## Notes

- This audit does **not** create RUL labels.
- This audit does **not** modify raw files.
- PU dataset under `data/raw/PU/` is out of scope for this script.
