export interface BearingCondition {
  condition_id: number;
  load_N: number;
  speed_rpm: number;
  description: string;
}

export interface BearingMetrics {
  mae_minutes: number | null;
  rmse_minutes: number | null;
  r2_score: number | null;
  phm_score: number | null;
}

export interface BearingDecision {
  action_triggered: boolean;
  trigger_elapsed_hours: number | null;
  warning_lead_hours: number | null;
  failure_incurred: boolean;
  final_recommended_action: string;
  realized_cost_medium: number;
}

export interface TrajectoryPoint {
  measurement_index: number;
  elapsed_seconds: number;
  elapsed_minutes: number;
  elapsed_hours: number;
  health_score: number;
  actual_rul_minutes: number;
  actual_rul_hours: number;
  predicted_rul_minutes: number;
  predicted_rul_hours: number;
  uncertainty_lower_80_min: number;
  uncertainty_upper_80_min: number;
  uncertainty_lower_90_min: number;
  uncertainty_upper_90_min: number;
  uncertainty_lower_95_min: number;
  uncertainty_upper_95_min: number;
  failure_risk_60m: number;
  failure_risk_percent: number;
  recommended_action: string;
  recommended_maintenance_minutes: number;
  expected_cost: number;
  cost_maintain_now: number;
  cost_continue_operation: number;
  candidate_costs: Record<string, number>;
}

export interface BearingDetail {
  bearing_id: string;
  cohort: string;
  condition: BearingCondition;
  total_lifetime_hours: number;
  total_lifetime_minutes: number;
  total_measurements: number;
  metrics: BearingMetrics;
  decision: BearingDecision;
  trajectory: TrajectoryPoint[];
}

export interface BearingSummaryItem {
  bearing_id: string;
  cohort: string;
  condition: BearingCondition;
  total_lifetime_hours: number;
  total_measurements: number;
  mae_minutes: number | null;
  rmse_minutes: number | null;
  r2_score: number | null;
  phm_score: number | null;
  action_triggered: boolean;
  trigger_elapsed_hours: number | null;
  warning_lead_hours: number | null;
  latest_health_score: number;
  latest_predicted_rul_min: number;
  latest_failure_risk_percent: number;
  latest_action: string;
  latest_expected_cost: number;
}

export interface PolicyScenarioResult {
  scenario: string;
  policy: string;
  total_realized_cost: number;
  average_cost_per_bearing: number;
  failures_count: number;
  preventive_interventions_count: number;
  mean_warning_lead_hours: number;
  cost_reduction_vs_RTF_percent: number;
  cost_reduction_vs_Always_Early_percent: number;
  cost_reduction_vs_Fixed_RUL_percent: number;
  cost_reduction_vs_Fixed_Time_percent: number;
}

export interface CostScenarioDefinition {
  name: string;
  description: string;
  C_PM: number;
  C_CM: number;
  C_DT: number;
  C_PL: number;
  C_INSP: number;
  T_PM: number;
  T_CM: number;
  total_planned_cost: number;
  total_unplanned_cost: number;
  critical_risk_p_star_percent: number;
}

export interface BreakEvenItem {
  predicted_rul_seconds: number;
  predicted_rul_hours: number;
  P_fail_immediate: number;
  P_fail_30min: number;
  P_fail_60min: number;
  critical_p_f_star: number;
  is_risk_above_critical: boolean;
  breakeven_C_PM_at_risk: number;
  recommended_action: string;
  recommended_maintenance_minutes: number;
  expected_total_cost: number;
}

export interface SensitivityGridItem {
  C_PM: number;
  penalty_multiplier: number;
  total_planned_cost: number;
  total_unplanned_cost: number;
  failure_penalty: number;
  critical_p_f_star: number;
  predicted_rul_seconds: number;
  recommended_action: string;
  recommended_maintenance_minutes: number;
  expected_total_cost: number;
  failure_risk: number;
}

export interface ModelSummaryItem {
  model: string;
  input_config: string;
  n_folds: number;
  MAE_mean: number;
  MAE_median: number;
  RMSE_mean: number;
  RMSE_median: number;
  R2_mean: number;
  R2_median: number;
  PHM_score_mean: number;
  early_MAE_mean: number;
  mid_MAE_mean: number;
  late_MAE_mean: number;
}

export interface GeneralizationGapItem {
  metric: string;
  development_cohort_lobo: number | string;
  external_full_test_set: number | string;
  gap_or_degradation: number | string;
}

export interface PipelineStage {
  stage_id: number;
  name: string;
  description: string;
}
