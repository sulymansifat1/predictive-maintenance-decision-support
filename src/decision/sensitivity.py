"""Sensitivity and break-even analysis for predictive maintenance decision support."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.decision.cost_model import CostParameters
from src.decision.decision_engine import MaintenanceDecisionEngine
from src.decision.risk_model import EmpiricalRiskModel


def calculate_critical_failure_probability(params: CostParameters) -> float:
    """Calculate critical break-even failure probability p_f* where Maintain Now equals Continue Operation.

    Formula:
        p_f* * Total_Unplanned_Cost = Total_Planned_Cost
        => p_f* = Total_Planned_Cost / Total_Unplanned_Cost
    """
    if params.total_unplanned_cost <= 0:
        return 1.0
    return float(np.clip(params.total_planned_cost / params.total_unplanned_cost, 0.0, 1.0))


def calculate_breakeven_preventive_cost(params: CostParameters, failure_prob: float) -> float:
    """Calculate maximum C_PM where Maintain Now is economically preferable to Continue Operation for given p_f.

    Formula:
        C_PM* = p_f * Total_Unplanned_Cost - (C_DT * T_PM)
    """
    p_f = max(0.0, min(1.0, float(failure_prob)))
    return float(p_f * params.total_unplanned_cost - (params.C_DT * params.T_PM))


def run_2d_sensitivity_grid(
    base_params: CostParameters,
    risk_model: EmpiricalRiskModel,
    predicted_rul_seconds: float,
    c_pm_range: list[float] | np.ndarray,
    failure_penalty_multipliers: list[float] | np.ndarray,
) -> pd.DataFrame:
    """Evaluate decision engine output over a 2D grid of C_PM and Failure Penalty multipliers."""
    rows = []
    base_unplanned = base_params.total_unplanned_cost
    base_planned = base_params.total_planned_cost
    base_pen = base_unplanned - base_planned

    for c_pm in c_pm_range:
        for mult in failure_penalty_multipliers:
            # Scale C_PL and C_CM to adjust penalty
            adj_cm = base_params.C_CM * mult
            adj_pl = base_params.C_PL * mult
            adj_params = CostParameters(
                scenario_name=f"Sens_PM_{c_pm:.0f}_PenMult_{mult:.2f}",
                description="2D Sensitivity test",
                C_PM=float(c_pm),
                C_CM=adj_cm,
                C_DT=base_params.C_DT,
                C_PL=adj_pl,
                C_INSP=base_params.C_INSP,
                T_PM=base_params.T_PM,
                T_CM=base_params.T_CM,
            )
            engine = MaintenanceDecisionEngine(adj_params, risk_model)
            out = engine.evaluate(predicted_rul_seconds)
            p_star = calculate_critical_failure_probability(adj_params)

            rows.append(
                {
                    "C_PM": float(c_pm),
                    "penalty_multiplier": float(mult),
                    "total_planned_cost": adj_params.total_planned_cost,
                    "total_unplanned_cost": adj_params.total_unplanned_cost,
                    "failure_penalty": adj_params.failure_penalty,
                    "critical_p_f_star": p_star,
                    "predicted_rul_seconds": predicted_rul_seconds,
                    "recommended_action": out.recommended_action,
                    "recommended_maintenance_minutes": out.recommended_maintenance_minutes,
                    "expected_total_cost": out.expected_total_cost,
                    "failure_risk": out.failure_risk_at_recommended,
                }
            )
    return pd.DataFrame(rows)


def run_breakeven_analysis_table(
    base_params: CostParameters,
    risk_model: EmpiricalRiskModel,
    predicted_ruls: list[float] | np.ndarray,
) -> pd.DataFrame:
    """Compute break-even properties across multiple predicted RUL levels."""
    rows = []
    p_star = calculate_critical_failure_probability(base_params)

    for rul in predicted_ruls:
        p_now = risk_model.estimate_failure_probability(rul, 0.0)
        p_30m = risk_model.estimate_failure_probability(rul, 1800.0)
        p_60m = risk_model.estimate_failure_probability(rul, 3600.0)
        c_pm_star = calculate_breakeven_preventive_cost(base_params, p_60m)

        engine = MaintenanceDecisionEngine(base_params, risk_model)
        out = engine.evaluate(rul)

        rows.append(
            {
                "predicted_rul_seconds": float(rul),
                "predicted_rul_hours": float(rul / 3600.0),
                "P_fail_immediate": p_now,
                "P_fail_30min": p_30m,
                "P_fail_60min": p_60m,
                "critical_p_f_star": p_star,
                "is_risk_above_critical": bool(p_60m >= p_star),
                "breakeven_C_PM_at_risk": c_pm_star,
                "recommended_action": out.recommended_action,
                "recommended_maintenance_minutes": out.recommended_maintenance_minutes,
                "expected_total_cost": out.expected_total_cost,
            }
        )
    return pd.DataFrame(rows)
