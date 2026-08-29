# STEP 7.1 — Expected vs. Realized Cost Audit

## Core Distinction
- **Expected Cost $\mathbb{E}[C]$ (Ex-Ante Decision Time)**: Computed before the future outcome is known, using the predicted RUL and empirical risk $P(RUL \le H)$. Used exclusively by `MaintenanceDecisionEngine.evaluate()` to select the optimal candidate action.
- **Realized Cost $C_{\text{realized}}$ (Ex-Post Evaluation Time)**: Computed after simulating the policy sequentially along the trajectory. Reflects whether a planned PM was triggered ($C_{PM} + C_{DT} T_{PM} + C_{INSP}$) or whether failure occurred ($C_{CM} + C_{DT} T_{CM} + C_{PL} + C_{INSP}$).

## Verification
- The code strictly isolates $\mathbb{E}[C]$ inside `decision_predictions.csv` and $C_{\text{realized}}$ inside `decision_metrics.csv` and `policy_comparison.csv`.
- Zero future actual RUL values were used to compute expected costs at decision time.
