# STEP 7.1 — Information-Flow & Leakage Audit

## 1. Audit Scope & Protocol
We inspected the entire code execution path for the decision engine in `src/decision/` and `src/training/simulate_decision.py`.

At any timestamp $t$, the information available to the system is evaluated against the following criteria:

| Information Component | Status | Verified Code Path | Leakage Present? |
| :--- | :---: | :--- | :---: |
| Point RUL Prediction $\widehat{RUL}(t)$ | **Allowed** | `simulate_decision.py:100` (`row['predicted_rul_seconds']`) | **NO** |
| Vibration Features at/before $t$ | **Allowed** | Precomputed in STEP 4 without future window mixing | **NO** |
| Health Indicator HI-B at/before $t$ | **Allowed** | Fitted fold-wise on training bearings | **NO** |
| Empirical Residual Error Pool | **Allowed** | `build_fold_risk_models()` filters `df['bearing_id'] != test_bearing` | **NO** |
| Cost Parameters ($C_{PM}, C_{CM}, \dots$) | **Allowed** | Predefined in `cost_parameters.yaml` | **NO** |
| Candidate Horizon Grid | **Allowed** | Discrete tuple $(10, 20, 30, 45, 60)\,\text{min}$ | **NO** |
| Actual Future RUL $RUL(t)$ | **Forbidden** | Excluded from `engine.evaluate()` | **NO** |
| Actual Failure Time $t_{\text{fail}}$ | **Forbidden** | Used only in post-decision policy evaluation | **NO** |
| Trajectory Endpoint / Length | **Forbidden** | Not passed to decision engine | **NO** |
| Held-out Bearing Residuals | **Forbidden** | Strictly excluded from `EmpiricalRiskModel` | **NO** |

## 2. Trace of Action Evaluation
In `src/decision/decision_engine.py`:
```python
def evaluate(self, predicted_rul_seconds: float) -> DecisionOutput:
    pred_rul = float(max(0.0, predicted_rul_seconds))
    uncertainty = self.risk_model.compute_uncertainty_interval(pred_rul)
    # Evaluates candidate actions solely using pred_rul, risk_model, and cost_params
```
`predicted_rul_seconds` is the only input passed to `evaluate()`.

## 3. Verdict
**LEAKAGE-FREE**: The decision engine and empirical risk estimation contain zero future information and zero held-out test data leakage.
