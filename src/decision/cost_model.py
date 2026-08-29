"""Parameterized cost model for rolling bearing maintenance decision support.

All cost values are explicit scenario assumptions for decision-support benchmarking,
NOT empirical measurements from the PRONOSTIA test rig.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CostParameters:
    """Configurable scenario cost parameters for predictive maintenance decision support."""

    scenario_name: str = "Medium_Consequence_Baseline"
    description: str = "Illustrative industrial scenario with moderate failure penalties"
    C_PM: float = 1000.0       # Preventive maintenance direct cost (planned parts & labor) [$]
    C_CM: float = 5000.0       # Corrective maintenance direct cost (emergency parts & labor) [$]
    C_DT: float = 1000.0       # Downtime cost per unit time [$/hour]
    C_PL: float = 2000.0       # Production loss / consequential penalty on catastrophic failure [$]
    C_INSP: float = 100.0      # Continuous monitoring and sensor inspection cost [$]
    T_PM: float = 1.0          # Planned downtime duration [hours]
    T_CM: float = 5.0          # Unplanned corrective downtime duration [hours]

    @property
    def total_planned_cost(self) -> float:
        """Deterministic cost of planned preventive intervention (excluding inspection)."""
        return self.C_PM + (self.C_DT * self.T_PM)

    @property
    def total_unplanned_cost(self) -> float:
        """Deterministic cost of unplanned corrective failure replacement (excluding inspection)."""
        return self.C_CM + (self.C_DT * self.T_CM) + self.C_PL

    @property
    def failure_penalty(self) -> float:
        """Incremental economic penalty incurred when failure occurs instead of planned maintenance."""
        return self.total_unplanned_cost - self.total_planned_cost

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CostParameters":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save_yaml(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: Path | str) -> "CostParameters":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)


# Standard Scenario Presets
SCENARIOS: dict[str, CostParameters] = {
    "Low_Consequence": CostParameters(
        scenario_name="Low_Consequence",
        description="Low failure consequence: redundant line, cheap replacement, minor downtime",
        C_PM=500.0,
        C_CM=1500.0,
        C_DT=200.0,
        C_PL=300.0,
        C_INSP=50.0,
        T_PM=1.0,
        T_CM=3.0,
    ),
    "Medium_Consequence": CostParameters(
        scenario_name="Medium_Consequence",
        description="Moderate failure consequence: standard production line, standard downtime impact",
        C_PM=1000.0,
        C_CM=5000.0,
        C_DT=1000.0,
        C_PL=2000.0,
        C_INSP=100.0,
        T_PM=1.0,
        T_CM=5.0,
    ),
    "High_Consequence": CostParameters(
        scenario_name="High_Consequence",
        description="High failure consequence: critical bottleneck equipment, severe downtime and safety penalties",
        C_PM=2000.0,
        C_CM=15000.0,
        C_DT=3000.0,
        C_PL=8000.0,
        C_INSP=200.0,
        T_PM=1.5,
        T_CM=8.0,
    ),
}


def compute_expected_cost_maintain_now(params: CostParameters) -> float:
    """Expected cost of immediate planned maintenance (Action A).

    Assumption: Immediate planned intervention resets failure risk in the immediate horizon.
    """
    return params.total_planned_cost + params.C_INSP


def compute_expected_cost_maintain_later(params: CostParameters, failure_prob: float) -> float:
    """Expected cost of scheduling maintenance at future horizon H (Action B).

    With probability (1 - failure_prob), maintenance occurs as planned (PM cost).
    With probability failure_prob, unexpected failure occurs before H (CM + downtime + production loss).
    """
    p_f = max(0.0, min(1.0, float(failure_prob)))
    return ((1.0 - p_f) * params.total_planned_cost) + (p_f * params.total_unplanned_cost) + params.C_INSP


def compute_expected_cost_continue(params: CostParameters, failure_prob: float) -> float:
    """Expected cost of continuing operation through horizon H without planned maintenance (Action C).

    With probability (1 - failure_prob), no intervention is needed in this horizon (cost = 0).
    With probability failure_prob, unexpected failure occurs (unplanned corrective failure cost).
    """
    p_f = max(0.0, min(1.0, float(failure_prob)))
    return (p_f * params.total_unplanned_cost) + params.C_INSP


def compute_cost_breakdown(
    params: CostParameters, action: str, failure_prob: float
) -> dict[str, float]:
    """Compute itemized expected cost components for auditability."""
    p_f = max(0.0, min(1.0, float(failure_prob)))
    if action == "Maintain_Now":
        return {
            "expected_PM_cost": params.C_PM,
            "expected_CM_cost": 0.0,
            "expected_downtime_cost": params.C_DT * params.T_PM,
            "expected_production_loss": 0.0,
            "expected_inspection_cost": params.C_INSP,
            "expected_total_cost": compute_expected_cost_maintain_now(params),
        }
    elif action == "Maintain_Later":
        return {
            "expected_PM_cost": (1.0 - p_f) * params.C_PM,
            "expected_CM_cost": p_f * params.C_CM,
            "expected_downtime_cost": ((1.0 - p_f) * params.C_DT * params.T_PM)
            + (p_f * params.C_DT * params.T_CM),
            "expected_production_loss": p_f * params.C_PL,
            "expected_inspection_cost": params.C_INSP,
            "expected_total_cost": compute_expected_cost_maintain_later(params, p_f),
        }
    elif action == "Continue_Operation":
        return {
            "expected_PM_cost": 0.0,
            "expected_CM_cost": p_f * params.C_CM,
            "expected_downtime_cost": p_f * params.C_DT * params.T_CM,
            "expected_production_loss": p_f * params.C_PL,
            "expected_inspection_cost": params.C_INSP,
            "expected_total_cost": compute_expected_cost_continue(params, p_f),
        }
    else:
        raise ValueError(f"Unknown action: {action}")
