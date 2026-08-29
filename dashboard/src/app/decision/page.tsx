"use client";

import React, { useState } from "react";
import BearingSelector from "@/components/BearingSelector";
import ScenarioSelector from "@/components/ScenarioSelector";
import StatusBadge from "@/components/StatusBadge";
import DataStrip from "@/components/DataStrip";
import ExpectedCostChart from "@/components/ExpectedCostChart";
import RiskCurveChart from "@/components/RiskCurveChart";
import { getBearingDetail, getPolicyBenchmarks } from "@/lib/dataLoader";

export default function DecisionPage() {
  const [selectedBearing, setSelectedBearing] = useState<string>("Bearing1_3");
  const [selectedScenario, setSelectedScenario] = useState<string>("Medium_Consequence");

  const bearingDetail = getBearingDetail(selectedBearing);
  const trajectory = bearingDetail?.trajectory || [];
  const lastPoint = trajectory[trajectory.length - 1];

  const policyData = getPolicyBenchmarks();
  const scenarioDef = policyData.cost_scenarios_definition[selectedScenario] || policyData.cost_scenarios_definition["Medium_Consequence"];

  const candidateCosts = lastPoint?.candidate_costs || {
    "Maintain_Now@0m": 2100.0,
    "Maintain_Later@10m": 2220.0,
    "Maintain_Later@20m": 2310.0,
    "Maintain_Later@30m": 2380.0,
    "Maintain_Later@45m": 2450.0,
    "Continue_Operation@60m": 604.0,
  };

  const isMaintainNow = Boolean(lastPoint?.recommended_action === "Maintain_Now");
  const currentRisk = lastPoint?.failure_risk_percent ?? 0.0;
  const isRiskAboveCritical = Boolean(currentRisk >= scenarioDef.critical_risk_p_star_percent);

  const decisionStrip = [
    {
      label: "Decision Recommendation",
      value: lastPoint?.recommended_action || "Continue_Operation",
      isAction: true,
      subtext: `Optimal Horizon: ${lastPoint?.recommended_maintenance_minutes.toFixed(0) || "0"} min`,
    },
    {
      label: "Minimum Expected Cost",
      value: lastPoint?.expected_cost ? `$${lastPoint.expected_cost.toFixed(2)}` : "$2,100.00",
      subtext: "Risk-neutral objective minimum",
      status: "normal" as const,
    },
    {
      label: "Estimated Failure Risk",
      value: lastPoint ? `${lastPoint.failure_risk_percent.toFixed(1)}%` : "Not available",
      subtext: `Break-even threshold p* = ${scenarioDef.critical_risk_p_star_percent.toFixed(1)}%`,
      status: isRiskAboveCritical ? ("critical" as const) : ("normal" as const),
    },
    {
      label: "Planned Maintenance Cost",
      value: `$${scenarioDef.total_planned_cost}`,
      subtext: `Direct ($${scenarioDef.C_PM}) + Downtime ($${scenarioDef.C_DT * scenarioDef.T_PM})`,
      status: "normal" as const,
    },
    {
      label: "Unplanned Failure Consequence",
      value: `$${scenarioDef.total_unplanned_cost}`,
      subtext: `Includes $${scenarioDef.C_PL} production penalty`,
      status: "critical" as const,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Top Header & Selectors */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base font-bold text-slate-900 tracking-tight">Maintenance Decision Engine</h1>
            <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200 text-[10px] font-mono">
              Cost Optimization Layer
            </span>
          </div>
          <p className="text-xs text-slate-700 mt-0.5">
            Evaluating candidate intervention timings across the discrete horizon grid to minimize expected operational cost
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <BearingSelector
            selectedBearing={selectedBearing}
            onSelectBearing={setSelectedBearing}
          />
          <ScenarioSelector
            selectedScenario={selectedScenario}
            onSelectScenario={setSelectedScenario}
          />
        </div>
      </div>

      {/* Decision Telemetry Data Strip */}
      <DataStrip items={decisionStrip} />

      {/* Primary Visual: Expected Cost Curve + Action Callout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left / Center: Expected Cost vs Maintenance Timing */}
        <div className="lg:col-span-8 p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
                Expected Total Cost vs. Candidate Maintenance Horizon
              </h3>
              <p className="text-[11px] text-slate-700">
                Evaluates E[Cost(H)] = (1 - p_f) · C_planned + p_f · C_unplanned + C_insp across candidate horizons
              </p>
            </div>
            <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
              Green = Cost Optimum
            </span>
          </div>

          <ExpectedCostChart
            candidateCosts={candidateCosts}
            recommendedAction={lastPoint?.recommended_action || "Continue_Operation"}
          />
        </div>

        {/* Right: Recommendation Card with Economic Summary */}
        <div className="lg:col-span-4 p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-4">
          <div className="pb-2 border-b border-slate-100">
            <span className="text-[10px] text-slate-700 uppercase tracking-wider font-mono font-semibold">
              Action Recommendation
            </span>
            <div className="mt-1">
              <StatusBadge action={lastPoint?.recommended_action || "Continue_Operation"} size="lg" />
            </div>
          </div>

          <div className="space-y-2 text-xs font-mono">
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Recommended Timing:</span>
              <span className="text-slate-900 font-bold">{lastPoint?.recommended_maintenance_minutes.toFixed(0) || "0"} min</span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Predicted RUL:</span>
              <span className="text-slate-900 font-bold">{lastPoint?.predicted_rul_minutes.toFixed(1)} min</span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Failure Risk P(H=60m):</span>
              <span className={`font-bold ${isRiskAboveCritical ? "text-red-700" : "text-slate-900"}`}>
                {lastPoint?.failure_risk_percent.toFixed(1)}%
              </span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Critical Break-Even (p*):</span>
              <span className="text-slate-900 font-bold">{scenarioDef.critical_risk_p_star_percent.toFixed(1)}%</span>
            </div>
          </div>

          <div className="p-3 rounded bg-slate-50 border border-slate-200 text-xs text-slate-700 space-y-1 font-sans leading-relaxed">
            <span className="font-bold text-slate-900 font-mono text-[11px] block">
              Core Optimization Principle
            </span>
            <p>
              When estimated risk p_f exceeds p*, expected risk costs outweigh immediate planned replacement expenses, triggering planned intervention.
            </p>
          </div>
        </div>
      </div>

      {/* Candidate Actions Table & 5-Step Numbered Engineering Decision Rationale */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Candidate Actions Detailed Table */}
        <div className="lg:col-span-7 p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Candidate Actions Evaluation Table
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Discrete evaluation points across the operational planning grid
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono tech-table">
              <thead>
                <tr>
                  <th>Action Option</th>
                  <th>Horizon</th>
                  <th>Failure Risk</th>
                  <th>Simulated Expected Cost</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(candidateCosts).map(([actKey, cost]) => {
                  let horizon = "0 min";
                  let isSelected = false;
                  if (actKey.includes("Now")) horizon = "0 min (Immediate)";
                  else if (actKey.includes("10m")) horizon = "10 min";
                  else if (actKey.includes("20m")) horizon = "20 min";
                  else if (actKey.includes("30m")) horizon = "30 min";
                  else if (actKey.includes("45m")) horizon = "45 min";
                  else if (actKey.includes("Continue")) horizon = "60 min (Max)";

                  if (actKey.startsWith(lastPoint?.recommended_action || "")) isSelected = true;

                  return (
                    <tr
                      key={actKey}
                      className={isSelected ? "bg-blue-50/60 font-semibold" : ""}
                    >
                      <td className="text-slate-900">
                        {actKey.split("@")[0].replace(/_/g, " ")}
                      </td>
                      <td className="text-slate-700">{horizon}</td>
                      <td className="text-slate-900">
                        {actKey.includes("Now")
                          ? "0.0%"
                          : actKey.includes("Continue")
                          ? `${lastPoint?.failure_risk_percent.toFixed(1)}%`
                          : "Moderate"}
                      </td>
                      <td className="font-bold text-slate-900">${Number(cost).toFixed(2)}</td>
                      <td>
                        {isSelected ? (
                          <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-300 text-[10px] font-bold">
                            Recommended
                          </span>
                        ) : (
                          <span className="text-slate-700 text-[10px]">Alternative</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* 5-Step Numbered Engineering Decision Rationale */}
        <div className="lg:col-span-5 p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Decision Rationale: 5-Step Engineering Flow
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Traceable quantitative progression from vibration to action
            </p>
          </div>

          <div className="space-y-2 text-xs text-slate-700">
            <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-start gap-2.5">
              <span className="w-5 h-5 rounded bg-slate-900 text-white font-mono font-bold text-[10px] flex items-center justify-center shrink-0">
                01
              </span>
              <div>
                <span className="font-bold text-slate-900 font-mono">Predicted Degradation</span>
                <p className="text-[11px] text-slate-700 mt-0.5 font-sans">
                  LSTM model predicts {lastPoint?.predicted_rul_minutes.toFixed(1)} min remaining useful life under {bearingDetail?.condition.speed_rpm} rpm regime.
                </p>
              </div>
            </div>

            <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-start gap-2.5">
              <span className="w-5 h-5 rounded bg-slate-900 text-white font-mono font-bold text-[10px] flex items-center justify-center shrink-0">
                02
              </span>
              <div>
                <span className="font-bold text-slate-900 font-mono">Estimated Failure Risk</span>
                <p className="text-[11px] text-slate-700 mt-0.5 font-sans">
                  Non-parametric empirical residual distribution indicates a {lastPoint?.failure_risk_percent.toFixed(1)}% probability of failure within 60 minutes.
                </p>
              </div>
            </div>

            <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-start gap-2.5">
              <span className="w-5 h-5 rounded bg-slate-900 text-white font-mono font-bold text-[10px] flex items-center justify-center shrink-0">
                03
              </span>
              <div>
                <span className="font-bold text-slate-900 font-mono">Economic Consequence</span>
                <p className="text-[11px] text-slate-700 mt-0.5 font-sans">
                  Planned intervention costs ${scenarioDef.total_planned_cost}; catastrophic seizure incurs ${scenarioDef.total_unplanned_cost} (ratio p* = {scenarioDef.critical_risk_p_star_percent.toFixed(1)}%).
                </p>
              </div>
            </div>

            <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-start gap-2.5">
              <span className="w-5 h-5 rounded bg-slate-900 text-white font-mono font-bold text-[10px] flex items-center justify-center shrink-0">
                04
              </span>
              <div>
                <span className="font-bold text-slate-900 font-mono">Minimum Expected Cost</span>
                <p className="text-[11px] text-slate-700 mt-0.5 font-sans">
                  Expected cost evaluated at ${lastPoint?.expected_cost.toFixed(2)} at optimal horizon {lastPoint?.recommended_maintenance_minutes.toFixed(0)}m.
                </p>
              </div>
            </div>

            <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-start gap-2.5">
              <span className="w-5 h-5 rounded bg-slate-900 text-white font-mono font-bold text-[10px] flex items-center justify-center shrink-0">
                05
              </span>
              <div>
                <span className="font-bold text-slate-900 font-mono">Recommended Intervention</span>
                <p className="text-[11px] text-slate-700 mt-0.5 font-sans">
                  {isMaintainNow ? "Trigger immediate preventive maintenance" : "Continue operation; monitor next vibration cycle"}.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Estimated Failure Risk Trajectory Chart */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
        <div className="flex items-center justify-between pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Estimated Failure Risk Progression vs. Critical Threshold
            </h3>
            <p className="text-[11px] text-slate-700">
              Discrete failure probability P(actual RUL ≤ 60 min | predicted RUL) over operating time
            </p>
          </div>
          <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-red-50 text-red-800 border border-red-200">
            Critical Threshold = {scenarioDef.critical_risk_p_star_percent.toFixed(1)}%
          </span>
        </div>

        {bearingDetail && (
          <RiskCurveChart
            data={bearingDetail.trajectory}
            criticalRiskPercent={scenarioDef.critical_risk_p_star_percent}
          />
        )}
      </div>
    </div>
  );
}
