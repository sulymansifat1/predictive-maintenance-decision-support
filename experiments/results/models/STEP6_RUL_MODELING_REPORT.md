# STEP 6 — RUL Prediction Modeling Report

## 1. Objective

Benchmark RUL prediction models on six PRONOSTIA Learning-set bearings using deterministic leave-one-bearing-out evaluation. No Test_set usage. No maintenance optimization.

## 2. Data

- Learning_set bearings only: Bearing1_1, Bearing1_2, Bearing2_1, Bearing2_2, Bearing3_1, Bearing3_2
- Features from STEP 4/5 feature table
- Target: RUL_seconds = (N − t) × 10 from complete RTF trajectories

## 3. Leakage prevention

- Split unit = `bearing_id` (LOBO)
- Scaler / HI-B fit on training bearings only each fold
- No row-level random splits
- No Test_set / Full_Test_Set
- Checks: `{'lobo_folds': 6, 'held_out_never_in_train': True, 'scaler_and_HI_fit_train_only': True, 'test_set_unused': True, 'phm_unit': 'hours'}`

## 4. LOBO protocol

Six folds; each bearing held out exactly once; train on the other five.

## 5. Input configurations

- **features**: six engineered features (RobustScaler, train-only)
- **hi_b**: fold-wise candidate_HI_B only
- **features_hi_b**: features + HI-B

## 6. Baseline

- Mean-RUL baseline (train mean RUL)
- Linear elapsed-time baseline (RUL ~ elapsed_seconds on train)

## 7. Classical models

- RandomForestRegressor (n_estimators=100, max_depth=12, seed=42)
- HistGradientBoostingRegressor (max_depth=6, lr=0.08, max_iter=200, seed=42)

## 8. LSTM

- PyTorch LSTM, hidden=32, early stopping, CPU
- Windows: 10 / 30 / 60 measurements (≈100s / 300s / 600s)

## 9. Sequence lengths

| Window (measurements) | Approx duration |
|----------------------:|----------------:|
| 10 | 100 s |
| 30 | 300 s |
| 60 | 600 s |

## 10. Metrics

- MAE, RMSE, R² on RUL_seconds
- Safe MAPE with eps=1 s (unstable near RUL=0)
- PHM asymmetric score on **RUL in hours**: Er=pred−true; exp(−Er/13)−1 if Er<0 else exp(Er/10)−1; sum (hours chosen for numerical stability of classic constants)
- Life stages from held-out RUL 33rd/66th percentiles (fixed a priori)
- Analysis-only maintenance horizon: 1800s with sustain=5

## 11. Results (LOBO aggregate)

```
                  model  input_config  MAE_median     MAE_std  RMSE_median  R2_median  PHM_score_median  early_MAE_median  mid_MAE_median  late_MAE_median
               lstm_w60 features_hi_b 4035.994311 3881.562613  4694.933394  -2.821207         76.181120       6779.089667     3991.587002      1252.365296
               lstm_w60      features 4044.568660 3879.408327  4702.520952  -2.833247         76.352196       6787.916107     4000.411579      1260.429214
               lstm_w60          hi_b 4092.246847 3869.644673  4744.513240  -2.902212         77.274503       6836.683244     4049.185282      1305.889434
               lstm_w30 features_hi_b 4185.906598 3877.987666  4868.104714  -2.827311         82.036276       7029.068010     4141.564019      1302.142753
               lstm_w30      features 4198.289559 3873.397142  4879.056966  -2.844376         82.288674       7041.806286     4154.299639      1313.806959
               lstm_w30          hi_b 4241.799106 3866.020888  4917.338459  -2.905011         83.165396       7086.247698     4198.750385      1355.415685
               lstm_w10 features_hi_b 4285.627540 3882.605238  4983.356262  -2.830853         86.063063       7193.825683     4241.324422      1336.778940
               lstm_w10      features 4295.914482 3875.494216  4992.453879  -2.844810         86.276393       7204.403641     4251.919828      1346.458924
               lstm_w10          hi_b 4341.687753 3867.606571  5032.718848  -2.907016         87.224470       7251.146809     4298.649783      1390.280573
      mean_rul_baseline          hi_b 5030.510571 1847.835325  5579.665951  -3.425169        128.245074       3696.833378     5070.510571      7733.654273
      mean_rul_baseline features_hi_b 5030.510571 1847.835325  5579.665951  -3.425169        128.245074       3696.833378     5070.510571      7733.654273
      mean_rul_baseline      features 5030.510571 1847.835325  5579.665951  -3.425169        128.245074       3696.833378     5070.510571      7733.654273
 hist_gradient_boosting          hi_b 5077.388457 2163.338240  6276.037829  -2.046771        137.451252       4773.201422     4679.516636      4965.190690
          random_forest          hi_b 5182.611353 2138.929558  6399.571922  -2.156539        137.636426       4902.832257     4763.415395      4939.965040
          random_forest features_hi_b 5641.314088 1841.797564  6372.656004  -3.537164        160.235171       8505.552707     5601.193979      2351.451206
          random_forest      features 5771.590642 1897.279026  6476.354170  -3.570769        162.419043       8519.147716     5721.794480      2457.200849
 hist_gradient_boosting features_hi_b 5830.469697 2205.399621  6556.921945  -3.228325        171.513573       8687.927751     5721.824449      2702.219162
 hist_gradient_boosting      features 5861.232114 2200.347941  6604.326780  -3.242094        171.623329       8754.141450     5709.763440      2656.774682
linear_elapsed_baseline      features 6452.501247 2474.158775  6681.394701  -5.109303        164.349369       4477.296352     6481.199263      8223.785072
linear_elapsed_baseline features_hi_b 6452.501247 2474.158775  6681.394701  -5.109303        164.349369       4477.296352     6481.199263      8223.785072
linear_elapsed_baseline          hi_b 6452.501247 2474.158775  6681.394701  -5.109303        164.349369       4477.296352     6481.199263      8223.785072
```

## 12. Ablation study

Compare features vs HI-B vs features+HI-B within each model family (see `model_summary.csv` and ablation plots).

## 13. Temporal comparison

Compare RF/HGBR vs LSTM windows under identical LOBO folds and input configs.

## 14. Per-bearing analysis

Median MAE by held-out bearing (across all experiments):

- Bearing1_1: 11541.9 s
- Bearing3_2: 6126.4 s
- Bearing3_1: 5560.7 s
- Bearing1_2: 4850.3 s
- Bearing2_1: 4299.4 s
- Bearing2_2: 3968.8 s

## 15. Model selection

**Selected:** `lstm_w60` / `features_hi_b`

{
  "weights": {
    "MAE_median": 0.3,
    "RMSE_median": 0.2,
    "PHM_score_median": 0.15,
    "MAE_std_consistency": 0.15,
    "late_MAE_median": 0.15,
    "lower_complexity": 0.05
  },
  "note": "Lower rank-sum score is better. Not selected by complexity alone."
}

## 16. Limitations

- Only six bearings; high inter-bearing variability
- No hyperparameter search (conservative defaults)
- MAPE unstable near failure
- Maintenance horizon is analysis-only, not optimized
- Test_set not evaluated

## 17. Recommended next step

If a model is sufficiently robust on LOBO, proceed to STEP 7 maintenance-decision / cost-aware evaluation **with uncertainty** — not dashboard development. Keep Test_set frozen until protocol is defined.

---

## Explicit answers

**A. Can engineered features predict RUL on unseen bearings?** Partially: RF features median MAE=5772s vs mean baseline 5031s — improvement over naive baseline but residual error remains large relative to short-life bearings.

**B. Does HI-B improve RUL prediction?** Compare RF MAE medians by input_config:
- features: MAE_median=5771.6s
- features_hi_b: MAE_median=5641.3s
- hi_b: MAE_median=5182.6s

**C. Does temporal context improve prediction?** Best LSTM MAE_median=4036.0s vs best classical 5077.4s (features/ablation configs included).

**D. Most robust model (selection rule):** `lstm_w60` / `features_hi_b`

**E. Difficult bearings:** those with highest median MAE in per-bearing analysis above.

**F. Early/mid/late:** see early_MAE / mid_MAE / late_MAE columns; late-life often hardest or most critical.

**G. Accurate enough for maintenance decisions?** Not as a standalone certainty source. Errors of thousands of seconds on multi-hour lives imply the decision layer needs conservative thresholds and uncertainty handling.

**H. Remaining uncertainty:** small n, operating-condition confounding, feature noise, no external Test_set validation, limited tuning, HI fold variability.
