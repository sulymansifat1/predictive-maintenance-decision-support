# STEP 7.1 — Uncertainty Estimation Audit

## 1. Mathematical Formulation of Empirical Uncertainty
Residual error is defined as:
$$e = \widehat{RUL} - RUL \iff RUL = \widehat{RUL} - e$$

For held-out bearing `Bearing1_2`:
- Total training residuals in pool: $M = 6368$ (derived strictly from 5 training bearings: Bearing1_1, Bearing2_1, Bearing2_2, Bearing3_1, Bearing3_2).
- Mean error: -8904.34 s
- Median absolute error: 6665.25 s
- Error standard deviation: 7311.89 s

### Empirical Quantiles:
- 10th percentile of error ($q_{10}$): -20979.08 s
- 90th percentile of error ($q_{90}$): -1116.63 s
- 5th percentile of error ($q_{05}$): -24162.60 s
- 95th percentile of error ($q_{95}$): -483.62 s

---

## 2. Worked Numerical Example (Bearing1_2 at Measurement 466)
- **Actual Elapsed Time**: 4650.0 s (1.29 hrs)
- **Actual Ground Truth RUL**: 4050.0 s (67.5 min)
- **Point Prediction $\widehat{RUL}$**: 197.4 s (3.3 min)

### Empirical Uncertainty Interval Calculation:
- **80% Empirical Interval**: $[\max(0, \hat{y} - q_{90}), \max(0, \hat{y} - q_{10})] = [1314.0\,\text{s}, 21176.4\,\text{s}]$ ([21.9 min, 352.9 min])
- **90% Empirical Interval**: $[\max(0, \hat{y} - q_{95}), \max(0, \hat{y} - q_{05})] = [681.0\,\text{s}, 24360.0\,\text{s}]$ ([11.3 min, 406.0 min])
- **95% Empirical Interval**: $[\max(0, \hat{y} - q_{97.5}), \max(0, \hat{y} - q_{02.5})] = [372.1\,\text{s}, 25951.7\,\text{s}]$ ([6.2 min, 432.5 min])

## 3. Verdict
**METHODOLOGICALLY SOUND**: The empirical intervals are non-parametric, signed, correctly inverted ($RUL = \hat{y} - e$), and contain zero held-out test data.