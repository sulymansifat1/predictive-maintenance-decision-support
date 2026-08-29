# STEP 5 — Health Indicator Construction and RUL Target Definition

## 1. Objective

Construct transparent health-indicator candidates, genuine run-to-failure RUL targets, leakage-safe scaling, and bearing-level evaluation infrastructure. **No RUL prediction model was trained.**

## 2. Dataset

- PRONOSTIA / IEEE PHM 2012 **Learning_set only**
- Bearings: Bearing1_1, Bearing1_2, Bearing2_1, Bearing2_2, Bearing3_1, Bearing3_2
- Feature source: `experiments/results/features/pronostia_learning_features.csv`
- Test_set / Full_Test_Set: **not used**

## 3. Selected features

- `horizontal_kurtosis`
- `horizontal_peak`
- `horizontal_peak_to_peak`
- `vertical_kurtosis`
- `vertical_peak_to_peak`
- `horizontal_rms`

## 4. Feature-selection rationale

Features were chosen from STEP 4 Learning-set ranking and degradation analysis (kurtosis, peak, peak-to-peak families; horizontal_rms as supporting energy). Means and other weak/noisy features were excluded. See `experiments/configs/rul_features.yaml`.

## 5. Exact RUL target definition

For complete trajectory length `N` and 1-based measurement index `t`:

```
RUL_measurements = N - t
RUL_seconds      = (N - t) * 10
RUL_minutes      = RUL_seconds / 60
RUL_hours        = RUL_seconds / 3600
```

- Final measurement: RUL = 0
- Failure endpoint: last measurement of the complete Learning trajectory
- Not defined from feature thresholds or HI
- `N` is **not** a model input feature

## 6. HI-A methodology

{
  "name": "equal_weight_robust_baseline",
  "steps": [
    "RobustScaler fit on training bearings only",
    "Orient increasing-with-degradation features by negation",
    "Equal-weight mean aggregation (explicit baseline)",
    "Affine map to [0,1] using training 5th/95th percentiles of aggregate"
  ]
}

## 7. HI-B methodology

{
  "name": "train_percentile_aggregation",
  "steps": [
    "Empirical CDF per feature from training raw values only",
    "For increasing features: oriented = 1 - train_percentile",
    "Equal-weight mean of oriented percentiles (already ~[0,1])"
  ]
}

## 8. HI-C methodology

{
  "name": "monotonicity_aware_weighted_robust",
  "steps": [
    "RobustScaler fit on training bearings only",
    "Orient increasing features by negation",
    "Weights \u221d mean |Spearman(feature, time)| over training bearings only",
    "Weighted sum + training 5th/95th affine map to [0,1]"
  ],
  "notes": "Weights are not learned from RUL; no supervised HI model."
}

## 9. Leakage prevention

- LOBO: held-out bearing excluded from scaler fit, HI weights, percentile refs
- No global permanent scaled feature matrix for training
- RUL not used as HI input
- Feature selection frozen from STEP 4 Learning-set only
- Automated leakage checks: `{'scaler_ok': True, 'scaler_error': None, 'hi_weights_ok': True, 'held_out_excluded_from_hi_fit': True, 'lobo_folds': 6, 'no_train_holdout_overlap': True}`

Note: the published `pronostia_learning_rul_dataset.csv` stores raw features plus reference HI series fit on all six bearings for archival visualization. Supervised CV / STEP 6 must re-fit transforms on training bearings only.

## 10. Bearing-level evaluation

Deterministic leave-one-bearing-out (6 folds). Unit of split: `bearing_id`.

## 11. HI evaluation results

| Rank | HI | med ρ(time) | med ρ(RUL) | med mono | med smooth | score |
|------|----|-------------|------------|----------|------------|-------|
| 1 | candidate_HI_B | -0.507 | 0.507 | -0.001 | 0.611 | 0.434 |
| 2 | candidate_HI_A | -0.419 | 0.419 | 0.005 | 0.705 | 0.381 |
| 3 | candidate_HI_C | -0.417 | 0.417 | 0.003 | 0.703 | 0.381 |

Per-fold details: `health_indicator_evaluation.csv`.

## 12. Best candidate HI

**Recommended by cross-bearing LOBO score:** `candidate_HI_B`

Selection is multi-criteria (consistency, monotonicity, smoothness, sensitivity), not maximum RUL correlation on a single bearing.

## 13. RUL dataset structure

- File: `experiments/results/rul/pronostia_learning_rul_dataset.csv`
- Metadata + selected raw features + HI candidates + RUL columns
- No trajectory length `N` column

## 14. Limitations

- Only six Learning bearings; not universal prognostic validity
- Time-domain features only
- HI remains noisy for some bearings (especially kurtosis-driven components)
- Reference dataset HI is not a substitute for fold-wise re-fitting
- No Test_set evaluation in this step

## 15. Recommended next step

STEP 6 may begin **RUL prediction modeling** using LOBO with training-only scalers and the frozen feature set / HI candidates — still without claiming generalization beyond Learning_set until Test_set protocols are defined.

---

## Explicit answers

**A. Why these features?** STEP 4 Learning-set evidence: strongest/most consistent degradation trends among peak, peak-to-peak, kurtosis families; horizontal_rms retained as classical supporting energy.

**B. Is the HI independent of RUL?** **Yes** as an input. RUL is used only after construction for evaluation metrics.

**C. Is RUL from actual RTF endpoints?** **Yes.** Endpoint is the last measurement of each complete Learning trajectory; RUL = N − t.

**D. Future leakage into features?** Raw features are per-measurement; no future-window normalization. LOBO evaluation re-fits without held-out bearing.

**E. Scaler leakage-safe?** **Yes** for LOBO API (`BearingFeatureScaler.fit` on train bearings only). Checks: True.

**F. HI weights leakage-safe?** **Yes** in LOBO: HI-C weights and HI-B references use training bearings only. Checks: True.

**G. Most robust HI across bearings (LOBO score):** `candidate_HI_B`

**H. Are six bearings enough for universal validity?** **No.** They support method development and cautious candidate selection only.

**I. Before RUL modeling:** freeze feature set; use fold-wise training-only transforms; decide whether model inputs are raw selected features, HI, or both; define metrics; keep Test_set unused until protocol is written.
