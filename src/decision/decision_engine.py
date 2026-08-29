"""AI-driven predictive maintenance decision engine.

Evaluates alternative maintenance actions across a discrete decision horizon grid
and selects the action with minimum expected operational cost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from src.decision.cost_model import (
    CostParameters,
    compute_cost_breakdown,
    compute_expected_cost_continue,
    compute_expected_cost_maintain_later,
    compute_expected_cost_maintain_now,
)
from src.decision.risk_model import EmpiricalRiskModel, UncertaintyInterval

DEFAULT_HORIZON_MINUTES: tuple[float, ...] = (10.0, 20.0, 30.0, 45.0, 60.0)
TIE_TOLERANCE_DOLLARS: float = 1.0


@dataclass
class ActionEvaluation:
    """Detailed evaluation of a single candidate maintenance action."""

    action: str                        # "Maintain_Now", "Maintain_Later", "Continue_Operation"
    candidate_maintenance_seconds: float # 0 for Now; H for Later; H_max for Continue
    candidate_maintenance_minutes: float
    failure_probability: float
    expected_PM_cost: float
    expected_CM_cost: float
    expected_downtime_cost: float
    expected_production_loss: float
    expected_inspection_cost: float
    expected_total_cost: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionOutput:
    """Complete decision-support recommendation and audit trail."""

    recommended_action: str
    recommended_maintenance_seconds: float
    recommended_maintenance_minutes: float
    expected_total_cost: float
    predicted_rul_seconds: float
    predicted_rul_hours: float
    failure_risk_at_recommended: float
    uncertainty_interval: UncertaintyInterval
    is_tie: bool = False
    tied_actions: list[str] = field(default_factory=list)
    all_candidate_actions: list[ActionEvaluation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        res = asdict(self)
        res["uncertainty_interval"] = self.uncertainty_interval.to_dict()
        res["all_candidate_actions"] = [a.to_dict() for a in self.all_candidate_actions]
        return res


class MaintenanceDecisionEngine:
    """Evaluates maintenance options under predicted RUL and empirical risk."""

    def __init__(
        self,
        cost_params: CostParameters,
        risk_model: EmpiricalRiskModel,
        horizon_minutes: tuple[float, ...] = DEFAULT_HORIZON_MINUTES,
        tie_tolerance: float = TIE_TOLERANCE_DOLLARS,
    ):
        self.cost_params = cost_params
        self.risk_model = risk_model
        self.horizon_minutes = tuple(sorted(horizon_minutes))
        self.horizon_seconds = tuple(m * 60.0 for m in self.horizon_minutes)
        self.tie_tolerance = float(tie_tolerance)
        self.max_horizon_seconds = max(self.horizon_seconds) if self.horizon_seconds else 3600.0

    def evaluate(self, predicted_rul_seconds: float) -> DecisionOutput:
        """Evaluate all candidate actions and select the cost-optimal decision."""
        pred_rul = float(max(0.0, predicted_rul_seconds))
        uncertainty = self.risk_model.compute_uncertainty_interval(pred_rul)

        candidates: list[ActionEvaluation] = []

        # 1. ACTION A: Maintain Now (H = 0)
        p_now = self.risk_model.estimate_failure_probability(pred_rul, 0.0)
        bd_now = compute_cost_breakdown(self.cost_params, "Maintain_Now", p_now)
        candidates.append(
            ActionEvaluation(
                action="Maintain_Now",
                candidate_maintenance_seconds=0.0,
                candidate_maintenance_minutes=0.0,
                failure_probability=p_now,
                expected_PM_cost=bd_now["expected_PM_cost"],
                expected_CM_cost=bd_now["expected_CM_cost"],
                expected_downtime_cost=bd_now["expected_downtime_cost"],
                expected_production_loss=bd_now["expected_production_loss"],
                expected_inspection_cost=bd_now["expected_inspection_cost"],
                expected_total_cost=bd_now["expected_total_cost"],
            )
        )

        # 2. ACTION B: Maintain Later (for each H in horizon grid)
        for h_min, h_sec in zip(self.horizon_minutes, self.horizon_seconds):
            p_later = self.risk_model.estimate_failure_probability(pred_rul, h_sec)
            bd_later = compute_cost_breakdown(self.cost_params, "Maintain_Later", p_later)
            candidates.append(
                ActionEvaluation(
                    action="Maintain_Later",
                    candidate_maintenance_seconds=h_sec,
                    candidate_maintenance_minutes=h_min,
                    failure_probability=p_later,
                    expected_PM_cost=bd_later["expected_PM_cost"],
                    expected_CM_cost=bd_later["expected_CM_cost"],
                    expected_downtime_cost=bd_later["expected_downtime_cost"],
                    expected_production_loss=bd_later["expected_production_loss"],
                    expected_inspection_cost=bd_later["expected_inspection_cost"],
                    expected_total_cost=bd_later["expected_total_cost"],
                )
            )

        # 3. ACTION C: Continue Operation (H = max horizon, no planned intervention)
        p_cont = self.risk_model.estimate_failure_probability(pred_rul, self.max_horizon_seconds)
        bd_cont = compute_cost_breakdown(self.cost_params, "Continue_Operation", p_cont)
        candidates.append(
            ActionEvaluation(
                action="Continue_Operation",
                candidate_maintenance_seconds=self.max_horizon_seconds,
                candidate_maintenance_minutes=self.max_horizon_seconds / 60.0,
                failure_probability=p_cont,
                expected_PM_cost=bd_cont["expected_PM_cost"],
                expected_CM_cost=bd_cont["expected_CM_cost"],
                expected_downtime_cost=bd_cont["expected_downtime_cost"],
                expected_production_loss=bd_cont["expected_production_loss"],
                expected_inspection_cost=bd_cont["expected_inspection_cost"],
                expected_total_cost=bd_cont["expected_total_cost"],
            )
        )

        # Find minimum expected cost
        min_cost = min(c.expected_total_cost for c in candidates)
        best_candidates = [
            c for c in candidates if abs(c.expected_total_cost - min_cost) <= self.tie_tolerance
        ]

        # Tie-breaking logic:
        # If Continue_Operation is tied with Maintain, choose Continue if failure risk is negligible;
        # otherwise choose the safest planned intervention (lower horizon).
        is_tie = len(best_candidates) > 1
        tied_action_names = [f"{c.action}@{c.candidate_maintenance_minutes:.0f}m" for c in best_candidates]

        # Deterministic winner selection:
        # 1. If Continue_Operation is in best_candidates:
        #    - If failure risk is low (p_f < 0.05), prefer Continue_Operation (no PM needed).
        #    - If all tied Maintain actions have p_f >= 0.95 (failure occurs before maintenance anyway),
        #      prefer Continue_Operation (unplanned corrective is inevitable, avoids post-mortem PM scheduling).
        # 2. Otherwise prefer earlier maintenance time (lower candidate_maintenance_seconds)
        cont_cand = next((c for c in best_candidates if c.action == "Continue_Operation"), None)
        if cont_cand is not None:
            if cont_cand.failure_probability < 0.05:
                winner = cont_cand
            elif all(c.failure_probability >= 0.95 for c in best_candidates if c.action != "Continue_Operation"):
                winner = cont_cand
            else:
                winner = min(best_candidates, key=lambda c: (c.expected_total_cost, c.candidate_maintenance_seconds))
        else:
            winner = min(best_candidates, key=lambda c: (c.expected_total_cost, c.candidate_maintenance_seconds))


        return DecisionOutput(
            recommended_action=winner.action,
            recommended_maintenance_seconds=winner.candidate_maintenance_seconds,
            recommended_maintenance_minutes=winner.candidate_maintenance_minutes,
            expected_total_cost=winner.expected_total_cost,
            predicted_rul_seconds=pred_rul,
            predicted_rul_hours=pred_rul / 3600.0,
            failure_risk_at_recommended=winner.failure_probability,
            uncertainty_interval=uncertainty,
            is_tie=is_tie,
            tied_actions=tied_action_names if is_tie else [],
            all_candidate_actions=candidates,
        )
