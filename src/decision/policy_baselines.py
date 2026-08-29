"""Benchmark maintenance policy baselines for decision-support evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.decision.cost_model import CostParameters


@dataclass
class PolicyOutcome:
    """Outcome of simulating a maintenance policy on a single bearing trajectory."""

    policy_name: str
    bearing_id: str
    action_triggered: bool
    trigger_measurement_index: int | None
    trigger_elapsed_seconds: float | None
    warning_lead_seconds: float | None
    failure_occurred_before_action: bool
    unnecessary_early_intervention: bool
    realized_cost: float
    pm_cost_incurred: float
    cm_cost_incurred: float
    downtime_cost_incurred: float
    production_loss_incurred: float
    inspection_cost_incurred: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "bearing_id": self.bearing_id,
            "action_triggered": self.action_triggered,
            "trigger_measurement_index": self.trigger_measurement_index,
            "trigger_elapsed_seconds": self.trigger_elapsed_seconds,
            "warning_lead_seconds": self.warning_lead_seconds,
            "failure_occurred_before_action": self.failure_occurred_before_action,
            "unnecessary_early_intervention": self.unnecessary_early_intervention,
            "realized_cost": self.realized_cost,
            "pm_cost_incurred": self.pm_cost_incurred,
            "cm_cost_incurred": self.cm_cost_incurred,
            "downtime_cost_incurred": self.downtime_cost_incurred,
            "production_loss_incurred": self.production_loss_incurred,
            "inspection_cost_incurred": self.inspection_cost_incurred,
        }


def evaluate_policy_on_trajectory(
    policy_name: str,
    bearing_id: str,
    measurement_indices: np.ndarray,
    elapsed_seconds: np.ndarray,
    actual_rul_seconds: np.ndarray,
    trigger_flags: np.ndarray,
    params: CostParameters,
) -> PolicyOutcome:
    """Evaluate whether a policy triggered timely PM vs catastrophic failure."""
    total_samples = len(measurement_indices)
    actual_failure_elapsed = float(elapsed_seconds[-1]) if total_samples > 0 else 0.0

    trigger_idx = None
    trigger_elapsed = None
    warning_lead = None

    for i in range(total_samples):
        if bool(trigger_flags[i]):
            trigger_idx = int(measurement_indices[i])
            trigger_elapsed = float(elapsed_seconds[i])
            warning_lead = max(0.0, actual_failure_elapsed - trigger_elapsed)
            break

    if trigger_elapsed is not None and trigger_elapsed < actual_failure_elapsed:
        # Timely Planned Maintenance occurred before actual catastrophic failure
        failure_occurred = False
        # Unnecessary early intervention if triggered with > 2 hours (>7200s) remaining
        actual_rul_at_trigger = actual_failure_elapsed - trigger_elapsed
        unnecessary_early = actual_rul_at_trigger > 7200.0

        pm_cost = params.C_PM
        cm_cost = 0.0
        dt_cost = params.C_DT * params.T_PM
        pl_cost = 0.0
        insp_cost = params.C_INSP
        total_cost = pm_cost + dt_cost + insp_cost
        action_triggered = True
    else:
        # Catastrophic failure occurred before maintenance intervention (or run-to-failure)
        failure_occurred = True
        unnecessary_early = False
        pm_cost = 0.0
        cm_cost = params.C_CM
        dt_cost = params.C_DT * params.T_CM
        pl_cost = params.C_PL
        insp_cost = params.C_INSP
        total_cost = cm_cost + dt_cost + pl_cost + insp_cost
        action_triggered = False
        warning_lead = 0.0

    return PolicyOutcome(
        policy_name=policy_name,
        bearing_id=bearing_id,
        action_triggered=action_triggered,
        trigger_measurement_index=trigger_idx,
        trigger_elapsed_seconds=trigger_elapsed,
        warning_lead_seconds=warning_lead,
        failure_occurred_before_action=failure_occurred,
        unnecessary_early_intervention=unnecessary_early,
        realized_cost=total_cost,
        pm_cost_incurred=pm_cost,
        cm_cost_incurred=cm_cost,
        downtime_cost_incurred=dt_cost,
        production_loss_incurred=pl_cost,
        inspection_cost_incurred=insp_cost,
    )


def simulate_fixed_time_policy(
    df_bearing: pd.DataFrame, params: CostParameters, fixed_time_seconds: float = 7200.0
) -> PolicyOutcome:
    """Baseline 1: Fixed-time maintenance (schedule PM at fixed operating duration)."""
    b = str(df_bearing["bearing_id"].iloc[0])
    meas = df_bearing["measurement_index"].to_numpy()
    elapsed = df_bearing["elapsed_seconds"].to_numpy(dtype=float)
    act_rul = df_bearing["actual_rul_seconds"].to_numpy(dtype=float)
    flags = elapsed >= fixed_time_seconds
    return evaluate_policy_on_trajectory(
        f"Fixed_Time_{fixed_time_seconds/3600:.1f}h", b, meas, elapsed, act_rul, flags, params
    )


def simulate_fixed_rul_threshold_policy(
    df_bearing: pd.DataFrame, params: CostParameters, rul_threshold_seconds: float = 1800.0
) -> PolicyOutcome:
    """Baseline 2: Fixed RUL-threshold maintenance (trigger PM when predicted RUL <= threshold)."""
    b = str(df_bearing["bearing_id"].iloc[0])
    meas = df_bearing["measurement_index"].to_numpy()
    elapsed = df_bearing["elapsed_seconds"].to_numpy(dtype=float)
    act_rul = df_bearing["actual_rul_seconds"].to_numpy(dtype=float)
    pred_rul = df_bearing["predicted_rul_seconds"].to_numpy(dtype=float)
    flags = pred_rul <= rul_threshold_seconds
    return evaluate_policy_on_trajectory(
        f"Fixed_RUL_Threshold_{rul_threshold_seconds/60:.0f}m", b, meas, elapsed, act_rul, flags, params
    )


def simulate_always_early_policy(
    df_bearing: pd.DataFrame, params: CostParameters, early_threshold_seconds: float = 3600.0
) -> PolicyOutcome:
    """Baseline 3: Always maintain early at first detection of degradation (e.g. predicted RUL <= 60m)."""
    b = str(df_bearing["bearing_id"].iloc[0])
    meas = df_bearing["measurement_index"].to_numpy()
    elapsed = df_bearing["elapsed_seconds"].to_numpy(dtype=float)
    act_rul = df_bearing["actual_rul_seconds"].to_numpy(dtype=float)
    pred_rul = df_bearing["predicted_rul_seconds"].to_numpy(dtype=float)
    flags = pred_rul <= early_threshold_seconds
    return evaluate_policy_on_trajectory(
        "Always_Maintain_Early_60m", b, meas, elapsed, act_rul, flags, params
    )


def simulate_run_to_failure_policy(
    df_bearing: pd.DataFrame, params: CostParameters
) -> PolicyOutcome:
    """Baseline 4: Run-to-Failure (Corrective maintenance only)."""
    b = str(df_bearing["bearing_id"].iloc[0])
    meas = df_bearing["measurement_index"].to_numpy()
    elapsed = df_bearing["elapsed_seconds"].to_numpy(dtype=float)
    act_rul = df_bearing["actual_rul_seconds"].to_numpy(dtype=float)
    flags = np.zeros(len(df_bearing), dtype=bool)
    return evaluate_policy_on_trajectory("Run_to_Failure", b, meas, elapsed, act_rul, flags, params)


def simulate_ai_decision_engine_policy(
    df_bearing: pd.DataFrame,
    params: CostParameters,
    recommended_actions: list[str] | np.ndarray,
    sustain_count: int = 3,
) -> PolicyOutcome:
    """AI-Driven Policy: Trigger PM when decision engine recommends Maintain_Now for sustained count."""
    b = str(df_bearing["bearing_id"].iloc[0])
    meas = df_bearing["measurement_index"].to_numpy()
    elapsed = df_bearing["elapsed_seconds"].to_numpy(dtype=float)
    act_rul = df_bearing["actual_rul_seconds"].to_numpy(dtype=float)

    raw_now = np.array([str(a) == "Maintain_Now" for a in recommended_actions])
    # Apply sustain filter to prevent false positive jitter
    flags = np.zeros(len(raw_now), dtype=bool)
    run = 0
    for i, flag in enumerate(raw_now):
        run = run + 1 if flag else 0
        if run >= sustain_count:
            flags[i] = True

    return evaluate_policy_on_trajectory(
        "AI_Decision_Engine_Risk_Aware", b, meas, elapsed, act_rul, flags, params
    )
