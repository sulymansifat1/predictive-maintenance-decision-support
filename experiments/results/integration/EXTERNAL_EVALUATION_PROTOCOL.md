# EXTERNAL EVALUATION PROTOCOL — PRONOSTIA Test Sets

**Document Status**: LOCKED & MANDATORY  
**Project**: AI-Driven Predictive Maintenance Decision Support for Rolling Bearings  
**Execution Phase**: STEP 8 — Final Research Integration & Evaluation  
**Date**: August 2026  

---

## 1. Objectives & Evaluation Context

The purpose of external evaluation is to assess how well the frozen predictive maintenance pipeline generalizes to completely unseen bearings operating under identical and varying industrial degradation dynamics.

---

## 2. Dataset Classification: Primary vs. Secondary

| Dataset | Nature of Trajectories | Number of Bearings | Primary / Secondary Role | Measurable Quantities |
| :--- | :--- | :---: | :---: | :--- |
| **`Full_Test_Set`** | **Complete Run-to-Failure** (all measurements up to $20g$ physical destruction) | 11 | **PRIMARY** | Full trajectory RUL error (MAE, RMSE, $R^2$, PHM score), life-fraction metrics (early, mid, late), actual warning lead time, failure prevention success, ex-post realized maintenance costs. |
| **`Test_set`** | **Truncated Trajectories** (stopped arbitrarily before failure) | 11 | **SECONDARY** | Point prediction at truncation timestamp; qualitative health state at end of record. (Cannot measure warning lead time or failure prevention without true endpoint). |

### Scientific Rationale for Primary Role of `Full_Test_Set`:
To validate an end-to-end maintenance decision-support system, one must observe whether the decision engine triggers planned intervention *before* the bearing physically seizes, and calculate the exact warning lead time and ex-post cost savings. This requires full run-to-failure history, which is provided exclusively by `Full_Test_Set`.

---

## 3. Step-by-Step Evaluation Protocol

For each external test bearing $b_{\text{ext}} \in \text{Full\_Test\_Set}$:

```mermaid
sequenceDiagram
    participant Raw as Raw Vibration CSVs
    participant Feat as Feature Extractor
    participant Pre as Frozen Scaler & HI-B
    participant Model as Frozen LSTM
    participant Dec as Decision Engine
    participant Eval as Retrospective Ex-Post Evaluator

    Note over Raw,Dec: Phase 1: Blind Online Feed-Forward Inference
    Raw->>Feat: Stream acc_XXXXX.csv
    Feat->>Pre: 6 Raw Vibration Features
    Pre->>Model: Scaled Features + HI-B (7D)
    Model->>Dec: Predicted RUL (W=60 window)
    Dec->>Dec: Compute Uncertainty, Risk, & Cost-Optimal Action
    
    Note over Dec,Eval: Phase 2: Frozen Decision Logging
    Dec->>Eval: Output Predictions & Recommended Actions
    
    Note over Eval: Phase 3: Retrospective Ex-Post Scoring (After Freeze)
    Eval->>Eval: Compare against actual RUL target (t_failure - t)
    Eval->>Eval: Calculate MAE, RMSE, R², PHM Score
    Eval->>Eval: Calculate Warning Lead Time & Realized Policy Costs
```

### Phase 1: Blind Feed-Forward Inference (Ex-Ante)
1. **Feature Extraction**: Read raw vibration CSV files sequentially; extract the identical 6 vibration features without modification.
2. **Preprocessing**: Apply frozen `BearingFeatureScaler` (fitted on `Learning_set`) to normalize features.
3. **Health Indicator**: Compute $HI_B$ using the frozen formula ($\gamma = 2.0$).
4. **Sequence Construction**: Build 60-measurement sliding windows with stride 1.
5. **RUL Point Prediction**: Pass sequences through the frozen LSTM model weights to produce $\widehat{RUL}(t)$.
6. **Empirical Uncertainty**: Map $\widehat{RUL}(t)$ to $80\%, 90\%, 95\%$ confidence intervals using the frozen training residual distribution.
7. **Failure Risk**: Estimate $P(RUL \le H)$ for candidate horizons $H \in \{0, 10, 20, 30, 45, 60\}\,\text{min}$.
8. **Decision Evaluation**: Evaluate expected costs $\mathbb{E}[C(a)]$ and select the optimal maintenance action.

### Phase 2: Retrospective Performance Evaluation (Ex-Post)
*Only after all predictions and decision traces are generated and frozen:*
9. **RUL Metrics**: Compute MAE, RMSE, $R^2$, bias, and PHM asymmetric score against genuine physical RUL $RUL(t) = t_{\text{failure}} - t$.
10. **Life-Stage Partitioning**: Calculate MAE for Early ($>60\%$ life), Mid ($20-60\%$), and Late ($<20\%$) degradation stages.
11. **Decision Policy Metrics**: Replay decisions sequentially to record trigger time, warning lead time, catastrophic failure prevention, and simulated realized costs ($C_{\text{realized}}$) across all cost scenarios.

---

## 4. Strict Non-Intervention Rule

**CRITICAL PROTOCOL REQUIREMENT**:
Under no circumstances may any parameter of the pipeline be adjusted in response to poor external test results. If the LSTM or decision engine performs suboptimally on specific bearings (e.g. abrupt failures or heavy noise), this must be reported as a genuine scientific limitation.
