# DATA QUARANTINE PROTOCOL — Research Integrity & Leakage Isolation

**Document Status**: LOCKED & MANDATORY  
**Project**: AI-Driven Predictive Maintenance Decision Support for Rolling Bearings  
**Execution Phase**: STEP 8 — Final Research Integration & Evaluation  
**Date**: August 2026  

---

## 1. Principle of Rigorous Data Quarantine

To guarantee scientific defensibility and eliminate all forms of data snooping, exploratory leakage, and post-hoc tuning bias, the PRONOSTIA repository is strictly partitioned into two quarantined zones: **Development Data** and **Frozen External Data**.

---

## 2. Partitioning Specifications

```mermaid
graph TD
    subgraph DevZone["DEVELOPMENT ZONE (Used for Training & Modeling)"]
        L["data/raw/PRONOSTIA/Learning_set/"]
        L1["Condition 1: Bearing1_1, Bearing1_2"]
        L2["Condition 2: Bearing2_1, Bearing2_2"]
        L3["Condition 3: Bearing3_1, Bearing3_2"]
    end

    subgraph ExtZone["QUARANTINED EXTERNAL ZONE (Evaluation Only)"]
        FTS["data/raw/PRONOSTIA/Full_Test_Set/ (Primary)"]
        TS["data/raw/PRONOSTIA/Test_set/ (Secondary Truncated)"]
        F1["Condition 1: Bearing1_3, Bearing1_4, Bearing1_5, Bearing1_6, Bearing1_7"]
        F2["Condition 2: Bearing2_3, Bearing2_4, Bearing2_5, Bearing2_6, Bearing2_7"]
        F3["Condition 3: Bearing3_3"]
    end

    DevZone -->|Fits Scalers, HI-B, LSTM, Risk Pool| FrozenArtifact[Frozen Model Artifact]
    ExtZone -.->|Strictly Quarantined during training| EvalEngine[External Evaluation Engine]
    FrozenArtifact --> EvalEngine
```

### Zone A: Development Data (Permitted for Training & Cross-Validation)
- **Path**: `data/raw/PRONOSTIA/Learning_set/`
- **Bearings**:
  - `Bearing1_1`, `Bearing1_2` (Condition 1: 1800 rpm, 4000 N)
  - `Bearing2_1`, `Bearing2_2` (Condition 2: 1650 rpm, 4200 N)
  - `Bearing3_1`, `Bearing3_2` (Condition 3: 1500 rpm, 5000 N)
- **Authorized Uses**:
  - Feature extraction & ranking (STEP 4)
  - Health indicator exploration & mathematical formulation (STEP 5)
  - Z-score scaler parameter computation ($\mu, \sigma$)
  - LSTM model training & inner validation early stopping
  - Empirical residual error pool formation for uncertainty and risk models
  - LOBO cross-validation benchmarking (STEP 6 & 6.1)

### Zone B: Quarantined External Data (Evaluation Only)
- **Path 1 (Primary)**: `data/raw/PRONOSTIA/Full_Test_Set/` (11 complete run-to-failure bearings)
  - `Bearing1_3`, `Bearing1_4`, `Bearing1_5`, `Bearing1_6`, `Bearing1_7`
  - `Bearing2_3`, `Bearing2_4`, `Bearing2_5`, `Bearing2_6`, `Bearing2_7`
  - `Bearing3_3`
- **Path 2 (Secondary)**: `data/raw/PRONOSTIA/Test_set/` (Truncated trajectory files)

---

## 3. Strict Quarantine Rules & Prohibitions

External data (`Full_Test_Set` and `Test_set`) **MUST NEVER** be used for:
1. **Feature Selection**: No external correlation, monotonicity, or mutual information metrics may influence the choice of vibration features.
2. **Health Indicator Selection**: HI-B mathematical formulas and scaling exponents ($\gamma$) are frozen.
3. **Model Selection**: The choice of LSTM architecture over baselines was finalized in STEP 6/6.1.
4. **Hyperparameter Tuning**: Learning rates, layer dimensions, dropout rates, batch sizes, sequence lengths, and early stopping patience cannot be tuned on external data.
5. **Scaler Parameterization**: Feature standardization scalers must be fitted strictly on `Learning_set` data.
6. **Uncertainty Calibration**: Residual distributions $e = \widehat{RUL} - RUL$ must originate exclusively from the development cohort.
7. **Cost Parameter Tuning**: Cost matrices ($C_{PM}, C_{CM}, C_{DT}, C_{PL}$) must remain fixed.
8. **Decision Threshold Tuning**: Sustain count (3 consecutive cycles) and horizon grid ($H \in \{0, 10, 20, 30, 45, 60\}\,\text{min}$) cannot be adjusted post-hoc.

---

## 4. Audit & Verification

All automated tests in the test suite verify that:
- Feature scalers ignore any external bearing rows during `.fit()`.
- Empirical risk models are initialized only with development residuals.
- Inference on external bearings is 100% feed-forward using frozen weights.
