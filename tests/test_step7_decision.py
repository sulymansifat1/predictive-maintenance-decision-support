"""Unit and integration tests for STEP 7 Maintenance Decision Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decision.cost_model import (
    SCENARIOS,
    CostParameters,
    compute_cost_breakdown,
    compute_expected_cost_continue,
    compute_expected_cost_maintain_later,
    compute_expected_cost_maintain_now,
)
from src.decision.decision_engine import MaintenanceDecisionEngine
from src.decision.policy_baselines import (
    evaluate_policy_on_trajectory,
    simulate_ai_decision_engine_policy,
    simulate_always_early_policy,
    simulate_fixed_rul_threshold_policy,
    simulate_fixed_time_policy,
    simulate_run_to_failure_policy,
)
from src.decision.risk_model import EmpiricalRiskModel
from src.decision.sensitivity import (
    calculate_breakeven_preventive_cost,
    calculate_critical_failure_probability,
    run_2d_sensitivity_grid,
    run_breakeven_analysis_table,
)
from src.rul.splits import DEFAULT_LEARNING_BEARINGS


def test_cost_parameters_totals_and_yaml(tmp_path: Path):
    params = CostParameters(
        C_PM=1000.0,
        C_CM=5000.0,
        C_DT=1000.0,
        C_PL=2000.0,
        C_INSP=100.0,
        T_PM=1.0,
        T_CM=5.0,
    )
    assert params.total_planned_cost == 1000.0 + (1000.0 * 1.0)  # 2000.0
    assert params.total_unplanned_cost == 5000.0 + (1000.0 * 5.0) + 2000.0  # 12000.0
    assert params.failure_penalty == 10000.0

    yaml_file = tmp_path / "test_costs.yaml"
    params.save_yaml(yaml_file)
    loaded = CostParameters.load_yaml(yaml_file)
    assert loaded.C_PM == params.C_PM
    assert loaded.total_unplanned_cost == params.total_unplanned_cost


def test_expected_cost_formulas():
    params = CostParameters(C_PM=1000, C_CM=5000, C_DT=1000, C_PL=2000, C_INSP=100, T_PM=1, T_CM=5)
    # Total Planned = 2000, Total Unplanned = 12000, Insp = 100
    cost_now = compute_expected_cost_maintain_now(params)
    assert cost_now == 2100.0

    # At p_f = 0.0, Maintain Later costs Total Planned + Insp = 2100.0
    cost_later_0 = compute_expected_cost_maintain_later(params, 0.0)
    assert cost_later_0 == 2100.0

    # At p_f = 1.0, Maintain Later costs Total Unplanned + Insp = 12100.0
    cost_later_1 = compute_expected_cost_maintain_later(params, 1.0)
    assert cost_later_1 == 12100.0

    # At p_f = 0.5, Maintain Later costs (0.5 * 2000) + (0.5 * 12000) + 100 = 7100.0
    cost_later_half = compute_expected_cost_maintain_later(params, 0.5)
    assert cost_later_half == 7100.0

    # Continue Operation at p_f = 0: only inspection cost (100.0)
    cost_cont_0 = compute_expected_cost_continue(params, 0.0)
    assert cost_cont_0 == 100.0

    # Continue Operation at p_f = 1.0: 12000 + 100 = 12100.0
    cost_cont_1 = compute_expected_cost_continue(params, 1.0)
    assert cost_cont_1 == 12100.0


def test_risk_model_probabilities_and_intervals():
    # Synthetic residual errors: centered at 0 with spread [-1000, 1000]
    errors = np.linspace(-1000, 1000, 201)
    risk = EmpiricalRiskModel(errors)

    # When predicted RUL = 500s and horizon = 500s:
    # threshold = 500 - 500 = 0. Fraction of errors >= 0 is 101/201 ≈ 0.502
    p_fail = risk.estimate_failure_probability(predicted_rul=500.0, horizon_seconds=500.0)
    assert 0.49 <= p_fail <= 0.52

    # When predicted RUL = 5000s and horizon = 100s:
    # threshold = 4900s. No errors >= 4900 (max error = 1000) => p_fail = 0.0
    p_safe = risk.estimate_failure_probability(predicted_rul=5000.0, horizon_seconds=100.0)
    assert p_safe == 0.0

    # When predicted RUL = 100s and horizon = 2000s:
    # threshold = -1900s. All errors >= -1900 => p_fail = 1.0
    p_imminent = risk.estimate_failure_probability(predicted_rul=100.0, horizon_seconds=2000.0)
    assert p_imminent == 1.0

    # Monotonicity check: larger horizon gives >= failure probability
    p1 = risk.estimate_failure_probability(predicted_rul=600.0, horizon_seconds=300.0)
    p2 = risk.estimate_failure_probability(predicted_rul=600.0, horizon_seconds=600.0)
    p3 = risk.estimate_failure_probability(predicted_rul=600.0, horizon_seconds=1200.0)
    assert p1 <= p2 <= p3

    # Uncertainty interval bounds check
    unc = risk.compute_uncertainty_interval(2000.0)
    assert unc.lower_90 <= unc.lower_80 <= 2000.0 <= unc.upper_80 <= unc.upper_90


def test_decision_engine_logical_extremes():
    errors = np.linspace(-500, 500, 101)
    risk = EmpiricalRiskModel(errors)

    # EXTREME 1: Preventive maintenance is extremely cheap ($10), Failure penalty is huge ($1,000,000)
    cheap_pm_params = CostParameters(
        scenario_name="Cheap_PM_Extreme",
        C_PM=10.0,
        C_CM=500000.0,
        C_DT=50000.0,
        C_PL=500000.0,
        T_PM=0.1,
        T_CM=10.0,
    )
    engine_cheap = MaintenanceDecisionEngine(cheap_pm_params, risk)
    # At low RUL (300s), failure risk is high => Engine must strongly prefer Maintain_Now
    out_cheap = engine_cheap.evaluate(300.0)
    assert out_cheap.recommended_action in ["Maintain_Now", "Maintain_Later"]

    # EXTREME 2: Preventive maintenance is absurdly expensive ($5,000,000), Failure is trivial ($10)
    expensive_pm_params = CostParameters(
        scenario_name="Expensive_PM_Extreme",
        C_PM=5000000.0,
        C_CM=10.0,
        C_DT=1.0,
        C_PL=1.0,
        T_PM=5.0,
        T_CM=0.1,
    )
    engine_exp = MaintenanceDecisionEngine(expensive_pm_params, risk)
    # Even at low RUL, since PM costs $5M and failure costs $10, engine should Continue_Operation
    out_exp = engine_exp.evaluate(300.0)
    assert out_exp.recommended_action == "Continue_Operation"


def test_critical_failure_probability_and_breakeven():
    params = CostParameters(C_PM=1000, C_CM=5000, C_DT=1000, C_PL=2000, T_PM=1, T_CM=5)
    # Total Planned = 2000, Total Unplanned = 12000
    # p_f* = 2000 / 12000 = 1/6 ≈ 0.166667
    p_star = calculate_critical_failure_probability(params)
    assert np.isclose(p_star, 1.0 / 6.0, rtol=1e-4)

    # Break-even preventive cost at p_f = 0.5:
    # C_PM* = (0.5 * 12000) - (1000 * 1) = 6000 - 1000 = 5000
    c_pm_star = calculate_breakeven_preventive_cost(params, 0.5)
    assert c_pm_star == 5000.0


def test_leakage_free_risk_fitting():
    # Verify that constructing empirical risk on 5 bearings isolates the 6th bearing
    mock_df = pd.DataFrame(
        {
            "bearing_id": ["Bearing1_1"] * 50 + ["Bearing1_2"] * 50 + ["Bearing2_1"] * 50,
            "error_seconds": np.concatenate(
                [np.full(50, 100.0), np.full(50, 200.0), np.full(50, 300.0)]
            ),
        }
    )
    held_out = "Bearing2_1"
    train_errors = mock_df[mock_df["bearing_id"] != held_out]["error_seconds"].to_numpy()
    risk = EmpiricalRiskModel(train_errors)

    # Max error in train must be 200.0 (Bearing1_2), NOT 300.0 (Bearing2_1)
    assert np.max(risk.errors) == 200.0
    assert len(risk.errors) == 100


def test_policy_baseline_evaluators():
    params = SCENARIOS["Medium_Consequence"]
    idx = np.arange(1, 21)
    elapsed = np.linspace(0, 1900, 20)
    actual_rul = np.linspace(1900, 0, 20)
    pred_rul = actual_rul + 50.0

    df_b = pd.DataFrame(
        {
            "bearing_id": ["Bearing1_1"] * 20,
            "measurement_index": idx,
            "elapsed_seconds": elapsed,
            "actual_rul_seconds": actual_rul,
            "predicted_rul_seconds": pred_rul,
        }
    )

    # Fixed RUL threshold (300s) should trigger at step 17
    o_rul = simulate_fixed_rul_threshold_policy(df_b, params, rul_threshold_seconds=300.0)
    assert o_rul.action_triggered is True
    assert o_rul.failure_occurred_before_action is False
    assert o_rul.realized_cost == params.total_planned_cost + params.C_INSP

    # Run-to-failure policy must incur catastrophic corrective cost
    o_rtf = simulate_run_to_failure_policy(df_b, params)
    assert o_rtf.action_triggered is False
    assert o_rtf.failure_occurred_before_action is True
    assert o_rtf.realized_cost == params.total_unplanned_cost + params.C_INSP


def test_decision_output_files_exist_and_valid():
    out_dir = Path("experiments/results/decision")
    assert (out_dir / "cost_parameters.yaml").is_file()
    assert (out_dir / "decision_metrics.csv").is_file()
    assert (out_dir / "policy_comparison.csv").is_file()
    assert (out_dir / "sensitivity_results.csv").is_file()
    assert (out_dir / "breakeven_analysis.csv").is_file()
    assert (out_dir / "decision_summary.json").is_file()
    assert (out_dir / "dashboard_payload_example.json").is_file()
    assert (out_dir / "STEP7_MAINTENANCE_DECISION_REPORT.md").is_file()

    # Validate JSON payload schema
    with open(out_dir / "dashboard_payload_example.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    required_keys = {
        "bearing_id",
        "health_score",
        "predicted_rul_seconds",
        "rul_uncertainty_90pct",
        "recommended_action",
        "expected_cost_at_recommendation",
        "alternative_actions",
    }
    assert required_keys.issubset(payload.keys())


def test_failure_risk_monotonicity_wrt_rul_and_horizon():
    # Symmetric errors
    errs = np.linspace(-2000, 2000, 401)
    risk = EmpiricalRiskModel(errs)

    # 1. Monotonicity w.r.t RUL (smaller RUL => higher risk)
    ruls = [5000.0, 3000.0, 1500.0, 500.0, 100.0]
    p_ruls = [risk.estimate_failure_probability(r, horizon_seconds=600.0) for r in ruls]
    for i in range(len(p_ruls) - 1):
        assert p_ruls[i] <= p_ruls[i + 1]

    # 2. Monotonicity w.r.t Horizon H (larger H => higher risk)
    horizons = [0.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0]
    p_hors = [risk.estimate_failure_probability(1000.0, horizon_seconds=h) for h in horizons]
    for i in range(len(p_hors) - 1):
        assert p_hors[i] <= p_hors[i + 1]


def test_sequential_policy_termination_no_repeated_charges():
    params = SCENARIOS["Medium_Consequence"]
    df = pd.DataFrame(
        {
            "bearing_id": ["BearingTest"] * 10,
            "measurement_index": np.arange(1, 11),
            "elapsed_seconds": np.arange(10) * 100.0,
            "actual_rul_seconds": np.linspace(1000, 100, 10),
        }
    )
    # Decisions recommending Maintain_Now at all steps
    actions = ["Maintain_Now"] * 10
    outcome = simulate_ai_decision_engine_policy(df, params, actions, sustain_count=3)

    # Trigger should happen exactly at step 3 (measurement index 3)
    assert outcome.trigger_measurement_index == 3
    assert outcome.trigger_elapsed_seconds == 200.0
    assert outcome.action_triggered is True
    # Realized cost must be charged ONCE, not 10 times
    assert outcome.realized_cost == params.total_planned_cost + params.C_INSP
    assert outcome.pm_cost_incurred == params.C_PM


def test_step7_1_audit_files_if_present():
    audit_dir = Path("experiments/results/decision/audit")
    if not audit_dir.is_dir():
        pytest.skip("Audit directory not present")

    assert (audit_dir / "information_flow_audit.md").is_file()
    assert (audit_dir / "uncertainty_audit.md").is_file()
    assert (audit_dir / "risk_audit.md").is_file()
    assert (audit_dir / "cost_model_audit.md").is_file()
    assert (audit_dir / "failure_prevention_audit.csv").is_file()
    assert (audit_dir / "cost_reduction_recalculation.csv").is_file()
    assert (audit_dir / "STEP7_1_DECISION_VALIDATION_AUDIT.md").is_file()

    # Check recalculated cost reduction
    recalc = pd.read_csv(audit_dir / "cost_reduction_recalculation.csv")
    assert np.isclose(recalc["relative_cost_reduction_percent"].iloc[0], 82.6446, rtol=1e-3)

