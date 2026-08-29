# Dashboard Data Mapping & Research Traceability Specification

**Project**: AI-Driven Predictive Maintenance Decision Support for Rolling Bearings  
**Target Application**: Final Web Dashboard (STEP 9)  
**Data Directory**: [`dashboard/src/data/`](file:///e:/Web%20Projects/PDM/bearing-maintenance-decision-support/dashboard/src/data/)  
**Generator Script**: [`scripts/build_dashboard_data.py`](file:///e:/Web%20Projects/PDM/bearing-maintenance-decision-support/scripts/build_dashboard_data.py)  

---

## 1. Overview of Data Architecture

The web dashboard is an interactive presentation layer consuming locked, verified research outputs from the `experiments/results/` hierarchy.
To guarantee instant browser performance without client-side lag or data fabrication, the preprocessing script [`build_dashboard_data.py`](file:///e:/Web%20Projects/PDM/bearing-maintenance-decision-support/scripts/build_dashboard_data.py) converts raw research CSVs into typed static JSON models.

```
Research Experiments Hierarchy (LOCKED)
  ├── experiments/results/integration/external_evaluation/
  ├── experiments/results/decision/step8_1_audit/
  ├── experiments/results/decision/
  ├── experiments/results/models/
  └── experiments/results/rul/
                ↓
    scripts/build_dashboard_data.py
                ↓
  dashboard/src/data/
  ├── bearings_summary.json
  ├── bearings/{bearing_id}.json
  ├── policy_benchmarks.json
  ├── sensitivity_data.json
  ├── model_evaluation.json
  └── methodology_metadata.json
```

---

## 2. Comprehensive Field-by-Field Data Mapping

### A. Bearing Health & Time-Series Trajectory
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Bearing Identifier** | `bearing_id` | `predictions.csv` | `bearing_id` | String ID (`Bearing1_3`, etc.) |
| **Elapsed Operating Time** | `trajectory[].elapsed_hours` | `predictions.csv` | `elapsed_seconds` | Divided by $3,600$ (Hours) |
| **Measurement Step Index** | `trajectory[].measurement_index` | `predictions.csv` | `measurement_index` | 1-indexed integer timestamp |
| **Health Indicator (HI-B)** | `trajectory[].health_score` | `predictions.csv` | `health_score` | Exponential distance $e^{-\gamma d}$ ($[0, 1]$) |
| **Degradation Stage** | UI Derived from `health_score` | `predictions.csv` | `health_score` | High ($>0.7$), Mod ($0.3\text{-}0.7$), Low ($<0.3$) |

### B. Remaining Useful Life (RUL) & Uncertainty
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Actual RUL** | `trajectory[].actual_rul_minutes` | `predictions.csv` | `actual_rul_seconds` | Divided by $60$ (Minutes) |
| **Predicted RUL** | `trajectory[].predicted_rul_minutes` | `predictions.csv` | `predicted_rul_seconds` | Divided by $60$ (Minutes) |
| **80% Uncertainty Band** | `trajectory[].uncertainty_lower_80_min` / `upper` | `predictions.csv` | `uncertainty_lower_80` / `upper_80` | Converted to Minutes |
| **90% Uncertainty Band** | `trajectory[].uncertainty_lower_90_min` / `upper` | `predictions.csv` | `uncertainty_lower_90` / `upper_90` | Converted to Minutes |
| **95% Uncertainty Band** | `trajectory[].uncertainty_lower_95_min` / `upper` | `predictions.csv` | `uncertainty_lower_95` / `upper_95` | Converted to Minutes |
| **MAE Metric** | `metrics.mae_minutes` | `rul_metrics.csv` | `mae_minutes` | Float in minutes |
| **RMSE Metric** | `metrics.rmse_minutes` | `rul_metrics.csv` | `rmse_minutes` | Float in minutes |
| **$R^2$ Score** | `metrics.r2_score` | `rul_metrics.csv` | `r2_score` | Float |
| **PHM Score** | `metrics.phm_score` | `rul_metrics.csv` | `phm_score` | Asymmetric penalty score |

### C. Failure Risk & Maintenance Decision
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Estimated Failure Risk (60m)** | `trajectory[].failure_risk_percent` | `predictions.csv` | `failure_risk_60m` | Multiplied by $100\%$ |
| **Recommended Action** | `trajectory[].recommended_action` | `predictions.csv` | `recommended_action` | Categorical (`Continue_Operation`, `Maintain_Now`) |
| **Recommended Timing** | `trajectory[].recommended_maintenance_minutes` | `predictions.csv` | `recommended_maintenance_seconds` | Converted to Minutes ($0$ for Now, $60$ for Continue) |
| **Expected Total Cost** | `trajectory[].expected_cost` | `predictions.csv` | `expected_cost_at_recommendation` | Expected cost in dollars ($) |
| **Candidate Actions Breakdown** | `trajectory[].candidate_costs` | `dynamic_decision_trace.csv` | `candidate_costs_json` | Itemized cost dictionary |

### D. Economic Scenarios & Policy Benchmarking
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Cost Scenario Presets** | `cost_scenarios_definition` | `cost_model.py` / `SCENARIOS` | $C_{\text{PM}}, C_{\text{CM}}, C_{\text{DT}}, C_{\text{PL}}, T_{\text{PM}}, T_{\text{CM}}$ | Direct scenario parameters ($) |
| **Total Realized Cost** | `scenarios_comparison[].total_realized_cost` | `policy_comparison_audit.csv` | `total_realized_cost` | Sum over 11 bearings ($) |
| **Catastrophic Failures** | `scenarios_comparison[].failures_count` | `policy_comparison_audit.csv` | `failures_count` | Integer count |
| **Cost Reduction vs RTF (%)** | `scenarios_comparison[].cost_reduction_vs_RTF_percent` | `policy_comparison_audit.csv` | `cost_reduction_vs_RTF_percent` | Verified exact percentage ($82.64\%$) |
| **Cost Reduction vs Always Early (%)** | `scenarios_comparison[].cost_reduction_vs_Always_Early_percent` | `policy_comparison_audit.csv` | `cost_reduction_vs_Always_Early_percent` | Exact $0.00\%$ |

### E. Sensitivity & Break-Even Analysis
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Break-Even Critical Risk $p^*$** | `breakeven_curve[].critical_p_f_star` | `breakeven_analysis.csv` | `critical_p_f_star` | Critical ratio $\frac{C_{\text{planned}}}{C_{\text{unplanned}}}$ |
| **Break-Even Preventive Cost $C_{\text{PM}}^*$** | `breakeven_curve[].breakeven_C_PM_at_risk` | `breakeven_analysis.csv` | `breakeven_C_PM_at_risk` | Max $C_{\text{PM}}$ in dollars ($) |
| **2D Sensitivity Heatmap Grid** | `sensitivity_grid[]` | `sensitivity_results.csv` | $C_{\text{PM}} \times \text{Multiplier} \rightarrow \text{Action}$ | Matrix of optimal actions |

### F. Model Evaluation & Generalization
| Dashboard Field / UI Component | JSON Path | Source Artifact File | Source Column / Entity | Transformation / Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Development LOBO Metrics** | `models_summary[]` | `model_summary.csv` | MAE, RMSE, $R^2$, PHM across models | 6-fold cross-validated means |
| **External Generalization Gap** | `generalization_gap[]` | `generalization_comparison.csv` | Development vs External test set | Direct delta comparison table |

---

## 3. Data Integrity & Quarantine Guarantees

1. **Quarantine Invariant**: Development and external datasets are strictly partitioned. Development models were trained exclusively on the 6 `Learning_set` bearings; the 11 `Full_Test_Set` bearings were used solely for blind external evaluation.
2. **Missing Data Policy**: If a metric is not present in the research outputs, it is represented as `null` and displayed as `"N/A"` on the frontend with no interpolation or artificial default zeroes.
