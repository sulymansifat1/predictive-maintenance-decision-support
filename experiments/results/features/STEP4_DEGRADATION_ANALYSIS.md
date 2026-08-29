# STEP 4 — Complete Learning-Set Degradation Analysis

## 1. Objective

Explore how measurable vibration characteristics evolve across complete PRONOSTIA run-to-failure trajectories and identify candidate signals for later health-indicator and RUL stages. **No ML training, RUL labels, maintenance decisions, or cost models were created.**

## 2. Dataset used

- Dataset: IEEE PHM 2012 / PRONOSTIA (FEMTO)
- Subset: **Learning_set only** (complete run-to-failure)
- Path: `data/raw/PRONOSTIA/Learning_set/`
- Test_set and Full_Test_Set were **not** used for feature selection

## 3. Six learning bearings

| Bearing | Condition | Acc measurements processed |
|---------|-----------|----------------------------|
| Bearing1_1 | 1 | 2803 |
| Bearing1_2 | 1 | 871 |
| Bearing2_1 | 2 | 911 |
| Bearing2_2 | 2 | 797 |
| Bearing3_1 | 3 | 515 |
| Bearing3_2 | 3 | 1637 |

**Total feature rows:** 7534

## 4. Data structure

- Sampling frequency (documented): **25600.0 Hz**
- Samples per acceleration file: **2560**
- Measurement interval: **10.0 s**
- File naming: `acc_XXXXX.csv`
- Ordering rule: sort by integer measurement index in filename (not filesystem order)
- Columns: hour, minute, second, microsecond, **horizontal accel**, **vertical accel**
- `elapsed_seconds = (measurement_index - 1) * 10.0`

## 5. Feature definitions

| Feature | Definition |
|---------|------------|
| mean | arithmetic mean |
| std | population std (divisor n) |
| rms | sqrt(mean(x²)) |
| min / max | extrema |
| peak | max(|x|) |
| peak_to_peak | max(x) − min(x) |
| kurtosis | **Fisher excess kurtosis** m4/m2² − 3 (Gaussian ≈ 0) |
| crest_factor | peak / RMS (NaN if RMS ≈ 0) |

Features computed separately for horizontal and vertical channels.
No trajectory normalization with future information. No smoothing during extraction.

## 6. Data-quality results

- All bearings successful: **True**
- Total NaN feature values: **0**
- Total Inf feature values: **0**
- Zero-RMS rows: **0**
- Failed/invalid files: **0**
- Chronological order OK: **True**
- Issue type counts: `{}`

Per-bearing success:

- Bearing1_1: success=True, processed=2803/2803, failed_files=0
- Bearing1_2: success=True, processed=871/871, failed_files=0
- Bearing2_1: success=True, processed=911/911, failed_files=0
- Bearing2_2: success=True, processed=797/797, failed_files=0
- Bearing3_1: success=True, processed=515/515, failed_files=0
- Bearing3_2: success=True, processed=1637/1637, failed_files=0

## 7. Raw feature observations

Raw plots are stored under `experiments/results/features/plots/raw/`. Primary evidence is the unsmoothed series. Across learning bearings, amplitude-related features (RMS, peak, peak-to-peak, std) typically show elevated late-life activity relative to early life on at least some bearings, with substantial bearing-to-bearing variability in path shape and noise.

## 8. Smoothed feature observations

Exploratory smoothing only: **rolling_median**, window **21** measurements (≈ 210 s). Smoothed plots are under `plots/smoothed/` and do **not** overwrite raw features. Smoothing helps visualize long-term drift but can mask short impulsive events that kurtosis/crest factor are intended to capture.

## 9. Cross-bearing comparison

Cross-bearing overlay plots show that degradation paths are **not identical** across bearings, even within the same operating condition. Condition 1 bearings are longer-lived on average (especially Bearing1_1), while Condition 3 trajectories are shorter. Trend direction for a given feature is more consistent for amplitude features than for impulsiveness features.

Condition-wise horizontal RMS trend summary:

- Condition 1: mean |Spearman|=0.475, classes=['increasing', 'highly_noisy']
- Condition 2: mean |Spearman|=0.559, classes=['increasing', 'increasing']
- Condition 3: mean |Spearman|=0.283, classes=['decreasing', 'non_monotonic']

## 10. Quantitative trend analysis

Early/late windows fixed a priori at first/last **10%** of each trajectory. Metrics: Spearman/Pearson vs measurement index, monotonicity, trend strength (|Spearman|), CV, early/late means, relative change, late-stage sensitivity.

High Spearman does **not** automatically imply a good prognostic indicator; cross-bearing consistency, noise, and late-stage behavior are also required.

## 11. Feature ranking

Ranking aggregates all six learning bearings without training a predictive model.

| Rank | Feature | Channel | Meaningful bearings | Median |Spearman| | Direction | Score |
|------|---------|---------|---------------------|-----------------|-----------|-------|
| 1 | kurtosis | horizontal | 5/6 | 0.441 | mostly_increasing | 0.512 |
| 2 | kurtosis | vertical | 4/6 | 0.438 | mostly_increasing | 0.476 |
| 3 | min | horizontal | 4/6 | 0.432 | mostly_decreasing | 0.375 |
| 4 | peak | horizontal | 4/6 | 0.419 | mostly_increasing | 0.369 |
| 5 | peak_to_peak | horizontal | 4/6 | 0.411 | mostly_increasing | 0.369 |
| 6 | peak_to_peak | vertical | 3/6 | 0.405 | mostly_increasing | 0.360 |
| 7 | max | vertical | 3/6 | 0.392 | mostly_increasing | 0.353 |
| 8 | peak | vertical | 3/6 | 0.394 | mostly_increasing | 0.350 |

## 12. Degradation-stage observations

Stages were **not** hard-coded as labels. Visual/statistical inspection suggests many trajectories are compatible with a rough progression: relatively stable early life → progressive change → stronger late-life activity. Onset was estimated with a transparent rule on horizontal RMS (rolling median baseline + 3×scale, sustained 5 points).

- **Bearing1_1**: onset status=`estimated`, onset_index=1367, rapid_final_stage=True
- **Bearing1_2**: onset status=`estimated`, onset_index=786, rapid_final_stage=True
- **Bearing2_1**: onset status=`estimated`, onset_index=167, rapid_final_stage=True
- **Bearing2_2**: onset status=`estimated`, onset_index=205, rapid_final_stage=True
- **Bearing3_1**: onset status=`estimated`, onset_index=493, rapid_final_stage=True
- **Bearing3_2**: onset status=`estimated`, onset_index=1604, rapid_final_stage=True

## 13. Candidate health indicators

- **horizontal_kurtosis** [recommended_candidate]: strengths=['meaningful trend on 5/6 bearings', 'direction consistent (mostly_increasing)', 'late-stage sensitivity observed']; weaknesses=['high noise (median CV=2.595)', 'can be bursty and non-monotonic under intermittent impacts']
- **vertical_kurtosis** [recommended_candidate]: strengths=['meaningful trend on 4/6 bearings', 'direction consistent (mostly_increasing)', 'late-stage sensitivity observed']; weaknesses=['high noise (median CV=4.602)', 'can be bursty and non-monotonic under intermittent impacts']
- **horizontal_peak** [recommended_candidate]: strengths=['meaningful trend on 4/6 bearings', 'direction consistent (mostly_increasing)', 'late-stage sensitivity observed']; weaknesses=['high noise (median CV=0.781)']
- **horizontal_peak_to_peak** [recommended_candidate]: strengths=['meaningful trend on 4/6 bearings', 'direction consistent (mostly_increasing)', 'late-stage sensitivity observed']; weaknesses=[]
- **vertical_peak_to_peak** [recommended_candidate]: strengths=['direction consistent (mostly_increasing)', 'late-stage sensitivity observed', 'physically interpretable vibration energy/amplitude measure']; weaknesses=['meaningful trend on only 3/6 bearings', 'high noise (median CV=0.883)']

Full candidate details: `health_indicator_candidates.json`.

## 14. Limitations

- Learning_set only (n=6 bearings); generalization to Test_set is not claimed.
- Time-domain features only; frequency/envelope features not yet studied.
- Operating condition effects are confounded with bearing identity.
- Onset rule is heuristic, not a validated physics failure threshold.
- No RUL labels, cost models, or maintenance policies in this step.
- Ranking score is a transparent heuristic, not an optimized prognostic metric.

## 15. Recommended next step

Construct a **transparent health indicator** from a small set of robust amplitude-based candidates (validated on Learning_set only so far), document normalization without future leakage, then define RUL only after HI behavior is reviewed — still without training complex black-box models prematurely. Hold out Test_set / Full_Test_Set until the HI definition is frozen.

---

## Explicit answers

**A. Strongest degradation trends:** horizontal_kurtosis, vertical_kurtosis, horizontal_min, horizontal_peak, horizontal_peak_to_peak

**B. Most consistent across bearings:** horizontal_kurtosis (consistency=1.00), vertical_kurtosis (consistency=1.00), horizontal_crest_factor (consistency=1.00), vertical_crest_factor (consistency=1.00), vertical_mean (consistency=1.00)

**C. Noisiest features (highest fraction highly_noisy across bearings):** vertical_mean=1.00, horizontal_mean=1.00, vertical_peak=0.50, vertical_min=0.50, vertical_peak_to_peak=0.50

**D. Horizontal vs vertical:** median ranking score by channel = {'horizontal': 0.3351613580274085, 'vertical': 0.34758115412341567}. Preferred channel by this aggregate: **vertical** (still verify per-feature; do not discard the other channel yet).

**E. Single-feature dominance:** top is `horizontal_kurtosis` with score 0.512; gap to #2 ≈ 0.037. No overwhelming single-feature monopoly — multi-feature caution remains.

**F. Similarity across operating conditions:** trajectories share a broad early-stable to late-elevated pattern for amplitude features, but lifespan, noise, and path shape differ by condition/bearing. Not interchangeable.

**G. Degradation onset evidence:** heuristic onset estimated for **6/6** bearings on horizontal RMS (6/6 with status=`estimated`, others low-confidence early or undetermined). Onset is plausible for some bearings but not uniquely defined.

**H. Rapid final deterioration:** evidence under the fixed last-vs-previous 10% rule for **6/6** bearings on horizontal RMS. Present in some but not all trajectories.

**I. Is a health indicator scientifically defensible?** **Conditionally yes** as a research construct based on amplitude-related features with partial cross-bearing support, provided it remains transparent, avoids test-set leakage, and is not oversold as a universal failure predictor from n=6 alone.

**J. Before RUL labels:** freeze a small HI definition; document scaling without future leakage; re-check monotonicity on Learning_set; only then derive RUL from complete RTF trajectories with an explicit failure definition; keep Test_set truncated evaluation separate.

**Least useful (lowest ranking scores):** horizontal_mean, vertical_mean, vertical_rms, vertical_std, vertical_crest_factor
