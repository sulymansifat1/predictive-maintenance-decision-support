"""Unit and audit validation tests for STEP 8.1: Decision Generalization Audit."""

from __future__ import annotations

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
)


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def mock_risk_model() -> EmpiricalRiskModel:
    # Synthetic symmetric errors centered near 0 with std ~1000s
    np.random.seed(42)
    errors = np.random.normal(0, 1000, size=2000)
    return EmpiricalRiskModel(errors)


@pytest.fixture
def medium_params() -> CostParameters:
    return SCENARIOS["Medium_Consequence"]


class TestDecisionEngineDynamicProperties:
    """Verify that the decision engine responds dynamically to RUL, risk, and costs."""

    def test_dynamic_action_transition(
        self, medium_params: CostParameters, mock_risk_model: EmpiricalRiskModel
    ):
        engine = MaintenanceDecisionEngine(medium_params, mock_risk_model)

        # High RUL -> Low risk -> Continue Operation
        dec_high = engine.evaluate(15000.0)  # ~4.1 hours
        assert dec_high.recommended_action == "Continue_Operation"
        assert dec_high.failure_risk_at_recommended < 0.05

        # Very Low RUL -> High risk -> Maintain Now
        dec_low = engine.evaluate(300.0)  # 5 minutes
        assert dec_low.recommended_action == "Maintain_Now"
        assert dec_low.failure_risk_at_recommended >= calculate_critical_failure_probability(medium_params)

    def test_expected_cost_ordering_and_breakeven(self, medium_params: CostParameters):
        p_star = calculate_critical_failure_probability(medium_params)
        assert abs(p_star - (2000.0 / 12000.0)) < 1e-5

        # Below p*: Continue is strictly cheaper than Maintain Now
        p_sub = p_star * 0.5
        cost_cont_sub = compute_expected_cost_continue(medium_params, p_sub)
        cost_now = compute_expected_cost_maintain_now(medium_params)
        assert cost_cont_sub < cost_now

        # Above p*: Maintain Now is strictly cheaper than Continue
        p_super = p_star * 1.5
        cost_cont_super = compute_expected_cost_continue(medium_params, p_super)
        assert cost_now < cost_cont_super

    def test_maintain_later_myopic_dominance(self, medium_params: CostParameters):
        """Mathematical proof: For p_f > 0, Maintain_Later is strictly dominated by Maintain_Now."""
        cost_now = compute_expected_cost_maintain_now(medium_params)
        for p_f in [0.01, 0.05, 0.10, 0.20, 0.50, 0.80]:
            cost_later = compute_expected_cost_maintain_later(medium_params, p_f)
            # Cost(Maintain_Later) = Cost(Maintain_Now) + p_f * failure_penalty
            expected_penalty = p_f * medium_params.failure_penalty
            assert abs(cost_later - (cost_now + expected_penalty)) < 1e-4
            assert cost_later > cost_now


class TestSequentialPolicySimulationSemantics:
    """Verify sequential stopping, no double billing, and single outcome per bearing."""

    def test_single_charge_and_early_stopping(self, medium_params: CostParameters):
        meas = np.arange(1, 101)
        elapsed = meas * 10.0
        act_rul = np.maximum(0.0, 1000.0 - elapsed)
        # Trigger PM at index 40
        flags = elapsed >= 400.0

        outcome = evaluate_policy_on_trajectory(
            "TestPolicy", "BearingTest", meas, elapsed, act_rul, flags, medium_params
        )

        assert outcome.action_triggered is True
        assert outcome.trigger_measurement_index == 40
        assert outcome.trigger_elapsed_seconds == 400.0
        assert outcome.failure_occurred_before_action is False
        assert outcome.realized_cost == medium_params.total_planned_cost + medium_params.C_INSP
        assert outcome.pm_cost_incurred == medium_params.C_PM
        assert outcome.cm_cost_incurred == 0.0
        assert outcome.production_loss_incurred == 0.0

    def test_catastrophic_failure_accounting(self, medium_params: CostParameters):
        meas = np.arange(1, 101)
        elapsed = meas * 10.0
        act_rul = np.maximum(0.0, 1000.0 - elapsed)
        # Never triggers PM
        flags = np.zeros(100, dtype=bool)

        outcome = evaluate_policy_on_trajectory(
            "TestPolicy", "BearingTest", meas, elapsed, act_rul, flags, medium_params
        )

        assert outcome.action_triggered is False
        assert outcome.failure_occurred_before_action is True
        assert outcome.realized_cost == medium_params.total_unplanned_cost + medium_params.C_INSP
        assert outcome.pm_cost_incurred == 0.0
        assert outcome.cm_cost_incurred == medium_params.C_CM
        assert outcome.production_loss_incurred == medium_params.C_PL


class TestAuditFilesAndCalculations:
    """Verify generated audit files, exact 82.6% cost reduction, and artifact integrity."""

    def test_audit_directory_and_files_exist(self, project_root: Path):
        audit_dir = project_root / "experiments" / "results" / "decision" / "step8_1_audit"
        assert audit_dir.is_dir()

        required_csvs = [
            "dynamic_decision_trace.csv",
            "ai_vs_always_early.csv",
            "policy_comparison_audit.csv",
            "policy_dominance.csv",
            "decision_boundary_analysis.csv",
        ]
        for c in required_csvs:
            f = audit_dir / c
            assert f.is_file(), f"Missing required audit CSV: {f}"
            assert f.stat().st_size > 0

        required_docs = [
            "STEP8_1_DECISION_GENERALIZATION_AUDIT.md",
            "failure_claim_audit.md",
            "corrections.md",
        ]
        for d in required_docs:
            f = audit_dir / d
            assert f.is_file(), f"Missing required audit doc: {f}"
            assert f.stat().st_size > 0

    def test_audit_plots_exist(self, project_root: Path):
        plots_dir = project_root / "experiments" / "results" / "decision" / "step8_1_audit" / "plots"
        assert plots_dir.is_dir()
        for i in range(1, 7):
            matches = list(plots_dir.glob(f"plot{i}_*.png"))
            assert len(matches) == 1, f"Missing plot {i} in {plots_dir}"

    def test_exact_82_6_percent_calculation(self, project_root: Path):
        comp_file = project_root / "experiments" / "results" / "decision" / "step8_1_audit" / "policy_comparison_audit.csv"
        df = pd.read_csv(comp_file)
        med_df = df[df["scenario"] == "Medium_Consequence"].set_index("policy")

        ai_cost = med_df.loc["AI_Decision_Engine_Risk_Aware", "total_realized_cost"]
        rtf_cost = med_df.loc["Run_to_Failure", "total_realized_cost"]
        ae_cost = med_df.loc["Always_Maintain_Early_60m", "total_realized_cost"]
        rul30_cost = med_df.loc["Fixed_RUL_Threshold_30m", "total_realized_cost"]

        assert ai_cost == 23100.0
        assert rtf_cost == 133100.0
        assert ae_cost == 23100.0
        assert rul30_cost == 33100.0

        # Exact cost reduction vs RTF
        expected_red_rtf = (133100.0 - 23100.0) / 133100.0 * 100.0
        assert abs(med_df.loc["AI_Decision_Engine_Risk_Aware", "cost_reduction_vs_RTF_percent"] - expected_red_rtf) < 1e-4
        assert abs(expected_red_rtf - 82.6446) < 1e-3

        # Exactly 0% vs Always Early
        assert med_df.loc["AI_Decision_Engine_Risk_Aware", "cost_reduction_vs_Always_Early_percent"] == 0.0

        # Outperforms Fixed RUL 30m
        assert med_df.loc["AI_Decision_Engine_Risk_Aware", "cost_reduction_vs_Fixed_RUL_percent"] > 30.0
