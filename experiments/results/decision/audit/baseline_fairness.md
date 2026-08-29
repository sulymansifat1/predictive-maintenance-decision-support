# STEP 7.1 — Baseline Policy Fairness Audit

## Policy Definitions & Parameters
1. **`Fixed_Time_2.0h`**: Fixed time maintenance at 2.0 operating hours ($7,200\,\text{s}$). Predefined industrial rule-of-thumb.
2. **`Fixed_RUL_Threshold_30m`**: Fixed point-prediction trigger whenever $\widehat{RUL} \le 30\,\text{min}$ ($1,800\,\text{s}$).
3. **`Always_Maintain_Early_60m`**: Ultra-conservative trigger at $\widehat{RUL} \le 60\,\text{min}$ ($3,600\,\text{s}$).
4. **`Run_to_Failure`**: Unmanaged run-to-failure baseline.

## Fairness Verification
- All baseline thresholds were predefined in `policy_baselines.py` prior to simulation.
- No baseline threshold was tuned or optimized on the held-out test bearings.
- All policies were evaluated on identical bearing trajectories under identical scenario costs.
