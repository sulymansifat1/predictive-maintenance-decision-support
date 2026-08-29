# METHODOLOGY FREEZE — AI-Driven Predictive Maintenance Research Pipeline

**Document Status**: LOCKED & FROZEN  
**Project**: AI-Driven Predictive Maintenance Decision Support for Rolling Bearings  
**Execution Phase**: STEP 8 — Final Research Integration & Evaluation  
**Date**: August 2026  

---

## 1. Scope & Freezing Statement

This document formally and permanently freezes the complete methodological architecture of the research pipeline. Under this protocol, **no feature sets, model hyper-parameters, loss functions, Health Indicator formulas, cost equations, or decision thresholds may be altered** based on external evaluation results (`Full_Test_Set` or `Test_set`). Any performance degradation or failure modes discovered on external data will be reported transparently as scientific findings.

---

## 2. Frozen Methodological Specifications

### 1. Feature Set
The vibration feature representation is strictly locked to the **6 features** selected in STEP 4 based exclusively on the `Learning_set` degradation ranking:
1. `horizontal_kurtosis` (Rank 1: Impulsive defect growth)
2. `horizontal_peak` (Rank 4: Maximum absolute amplitude)
3. `horizontal_peak_to_peak` (Rank 5: Peak-to-peak span)
4. `vertical_kurtosis` (Rank 2: Vertical impulsive content)
5. `vertical_peak_to_peak` (Rank 7: Vertical excursion)
6. `horizontal_rms` (Rank 16: Total mechanical energy / baseline power)

### 2. Health Indicator Construction (HI-B)
- **Model**: Exponential degradation composite index:
  $$HI_B(t) = 1.0 - \text{clip}\left(\frac{\exp(\gamma \cdot \bar{z}(t)) - 1.0}{\exp(\gamma) - 1.0}, 0.0, 1.0\right)$$
  where $\bar{z}(t)$ is the mean of the 6 scaled vibration features and $\gamma = 2.0$.
- **Training-Safety Rule**: Fitted strictly on training bearings; no target RUL or future trajectory data is used in HI construction.

### 3. RUL Target Formulation
- **Target**: Genuine run-to-failure physical time (seconds remaining until test-rig emergency vibration shutdown threshold $20g$ is reached):
  $$RUL(t_k) = t_{\text{failure}} - t_k = (K - k) \cdot \Delta t$$
  where $\Delta t = 10.0\,\text{s}$ and $K$ is the final recorded measurement index.

### 4. Leakage-Safe Scaling Strategy
- **Standardization**: Feature-wise z-score scaling:
  $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
- **Quarantine**: Means $\mu_{\text{train}}$ and standard deviations $\sigma_{\text{train}}$ are computed strictly from the training cohort. External test bearings never contribute to scaling statistics.

### 5. Outer Validation Protocol (LOBO)
- **Protocol**: Leave-One-Bearing-Out (LOBO) cross-validation across all available bearings in the development cohort ($n=6$).

### 6. Inner Validation Strategy (Nested LOBO)
- **Early Stopping Protocol**: For each outer fold with 5 training bearings, an inner bearing-level split uses 4 bearings for training and the 5th bearing as the validation set.
- Under zero circumstances are validation samples randomly sampled from the same bearing time series.

### 7. Deep Learning Architecture (LSTM)
- **Model Type**: 2-layer Recurrent Neural Network with Long Short-Term Memory cells.
- **Hidden Dimension**: 64 units per layer.
- **Dropout**: $p = 0.20$ between recurrent layers.
- **Optimization**: Adam optimizer ($\text{lr} = 0.001$, $\text{weight\_decay} = 10^{-4}$).
- **Loss Function**: Mean Squared Error ($\text{MSE}$).
- **Batch Size**: 32 sequences.
- **Early Stopping Patience**: 15 epochs without inner validation loss improvement.

### 8. Temporal Sequence Construction
- **Lookback Window**: $W = 60$ measurements ($10.0\,\text{minutes}$ of historical vibration).
- **Stride**: 1 measurement step ($10.0\,\text{seconds}$).
- **Input Dimension**: $60 \times 7$ (6 vibration features + 1 HI-B).

### 9. Empirical Uncertainty Estimation
- **Residual Definition**: Signed prediction error $e = \widehat{RUL} - RUL$.
- **Quantile Inversion**: Non-parametric empirical confidence intervals:
  $$[\text{Lower}_{1-\alpha}, \text{Upper}_{1-\alpha}] = [\max(0, \widehat{RUL} - q_{1-\alpha/2}(e)), \max(0, \widehat{RUL} - q_{\alpha/2}(e))]$$
  computed strictly over training fold residual pools ($M \approx 4,000$ to $6,000$ points).

### 10. Failure-Risk Formulation
- **Risk Equation**:
  $$P(\text{RUL} \le H) = P(e \ge \widehat{RUL} - H) = \frac{1}{M} \sum_{j=1}^M \mathbb{I}\left(e_j \ge \widehat{RUL} - H\right)$$
- Obeying monotonicity: $\frac{\partial P}{\partial \widehat{RUL}} \le 0$ and $\frac{\partial P}{\partial H} \ge 0$.

### 11. Maintenance Cost Model & Scenarios
- **Expected Cost Equations**:
  - $\mathbb{E}[C(\text{Now})] = C_{PM} + C_{DT} \cdot T_{PM} + C_{INSP}$
  - $\mathbb{E}[C(\text{Later}(H))] = (1 - p_f)[C_{PM} + C_{DT} \cdot T_{PM}] + p_f[C_{CM} + C_{DT} \cdot T_{CM} + C_{PL}] + C_{INSP}$
  - $\mathbb{E}[C(\text{Continue})] = p_f[C_{CM} + C_{DT} \cdot T_{CM} + C_{PL}] + C_{INSP}$
- **Baseline Scenario (Medium Consequence)**:
  - $C_{PM} = \$1,000$, $C_{CM} = \$5,000$, $C_{DT} = \$1,000/\text{hour}$, $C_{PL} = \$2,000$, $C_{INSP} = \$100$
  - $T_{PM} = 1.0\,\text{hour}$, $T_{CM} = 5.0\,\text{hours}$.
  - Total Planned Cost = $\$2,000$, Total Unplanned Cost = $\$12,000$.
  - Break-even risk: $p_f^* = \frac{\$2,000}{\$12,000} = 16.67\%$.

### 12. Maintenance Action Grid
- Discrete candidate intervention horizons: $H \in \{0, 10, 20, 30, 45, 60\}\,\text{minutes}$.
- Work Order Confirmation Threshold: 3 consecutive `Maintain_Now` recommendations.

### 13. Benchmark Baseline Policies
1. `Fixed_Time_2.0h`: Preventive replacement at exactly $t = 2.0\,\text{hours}$ ($7200\,\text{s}$).
2. `Fixed_RUL_Threshold_30m`: Preventive replacement when $\widehat{RUL} \le 30\,\text{min}$ ($1800\,\text{s}$).
3. `Always_Maintain_Early_60m`: Preventive replacement when $\widehat{RUL} \le 60\,\text{min}$ ($3600\,\text{s}$).
4. `Run_to_Failure`: No planned maintenance; run until catastrophic seizure.

### 14. Sensitivity Parameter Ranges
- $C_{PM} \in [\$200, \$500, \$1000, \$2000, \$5000]$
- $C_{CM} \in [\$1000, \$3000, \$5000, \$10000, \$20000]$
- $C_{DT} \in [\$100, \$500, \$1000, \$2500, \$5000]/\text{hour}$
- $C_{PL} \in [\$0, \$1000, \$2000, \$5000, \$10000]$

### 15. Evaluation Metrics
- **RUL Metrics**: Mean Absolute Error ($\text{MAE}$), Root Mean Squared Error ($\text{RMSE}$), Coefficient of Determination ($R^2$), PHM-2012 Asymmetric Scoring Function ($S_{\text{PHM}}$), Early-life MAE ($>60\%$ life), Mid-life MAE ($20-60\%$), Late-life MAE ($<20\%$).
- **Decision Metrics**: Planned Maintenance Trigger Rate, Catastrophic Failures Prevented, Warning Lead Time, Ex-Post Realized Cost ($C_{\text{realized}}$), Relative Cost Reduction vs Run-to-Failure ($\% \Delta C$).
