# STEP 7.1 — Audit Corrections & Reporting Qualifications

## Summary of Audit Findings & Documented Qualifications

### 1. Qualification on '6/6 Failure Prevention'
- **Issue**: The original STEP 7 report stated *"6 out of 6 bearings prevented catastrophic failure"*, which might be misconstrued as perfect predictive timing.
- **Evidence**: On 5 out of 6 bearings, the decision engine triggered `Maintain Now` at $t \approx 10\,\text{min}$ ($590-610\,\text{s}$) because early-life RUL underprediction led the risk model to estimate $P(RUL \le 60\text{m}) > 16.7\%$.
- **Correction**: Rephrased the claim in [`STEP7_1_DECISION_VALIDATION_AUDIT.md`](file:///e:/Web%20Projects/PDM/bearing-maintenance-decision-support/experiments/results/decision/audit/STEP7_1_DECISION_VALIDATION_AUDIT.md) to explicitly state that the policy acted in an **ultra-conservative risk-hedging mode**, trading healthy residual component life for guaranteed avoidance of catastrophic failure.

### 2. Qualification on '82.6% Cost Reduction'
- **Issue**: High percentage cost reduction ($82.6\%$) must be clearly contextualized against scenario assumptions.
- **Evidence**: The calculation is arithmetically exact based on $\$12,600$ vs $\$72,600$ realized costs under the Medium scenario.
- **Correction**: Explicitly emphasized that this cost reduction is a **simulated scenario result** under assumed penalty parameters ($C_{CM}=\$5,000, C_{DT}=\$1,000/h, C_{PL}=\$2,000$), not empirical factory data.

### 3. Separation of Expected vs Realized Cost
- **Issue**: Ensure expected cost at decision time is never conflated with realized historical outcome.
- **Evidence**: Traced code; decision engine uses strictly predicted risk $\mathbb{E}[C]$ at decision time, and realized costs are recorded separately in post-simulation evaluation.
- **Correction**: Documented explicit schema separation in `audit/expected_vs_realized_cost.md`.
