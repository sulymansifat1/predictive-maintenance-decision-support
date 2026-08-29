"use client";

import React, { useState } from "react";
import ScenarioSelector from "@/components/ScenarioSelector";
import PolicyComparisonChart from "@/components/PolicyComparisonChart";
import SensitivityHeatmap from "@/components/SensitivityHeatmap";
import DataStrip from "@/components/DataStrip";
import { getPolicyBenchmarks, getSensitivityData } from "@/lib/dataLoader";

export default function EconomicsPage() {
  const [selectedScenario, setSelectedScenario] = useState<string>("Medium_Consequence");

  const policyData = getPolicyBenchmarks();
  const sensitivityData = getSensitivityData();

  const scenarios = policyData.cost_scenarios_definition;
  const currentScenario = scenarios[selectedScenario] || scenarios["Medium_Consequence"];

  const filteredPolicies = policyData.scenarios_comparison.filter(
    (p) => p.scenario === selectedScenario
  );

  const scenarioStrip = [
    {
      label: "Direct Preventive (C_PM)",
      value: `$${currentScenario.C_PM.toFixed(0)}`,
      subtext: `Planned Downtime: ${currentScenario.T_PM}h`,
      status: "normal" as const,
    },
    {
      label: "Corrective Direct (C_CM)",
      value: `$${currentScenario.C_CM.toFixed(0)}`,
      subtext: `Failure Downtime: ${currentScenario.T_CM}h`,
      status: "warning" as const,
    },
    {
      label: "Downtime Rate (C_DT)",
      value: `$${currentScenario.C_DT.toFixed(0)}`,
      unit: "/h",
      subtext: `Planned DT: $${currentScenario.C_DT * currentScenario.T_PM}`,
      status: "normal" as const,
    },
    {
      label: "Planned Total (C_planned)",
      value: `$${currentScenario.total_planned_cost}`,
      subtext: "Baseline intervention",
      status: "normal" as const,
    },
    {
      label: "Break-Even Risk (p*)",
      value: `${currentScenario.critical_risk_p_star_percent.toFixed(1)}%`,
      subtext: "C_planned / C_unplanned",
      status: "critical" as const,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Top Header & Scenario Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <div>
          <h1 className="text-base font-bold text-slate-900 tracking-tight">Economic &amp; Sensitivity Analysis</h1>
          <p className="text-xs text-slate-700 mt-0.5">
            Cost-parameterized policy evaluation, 2D sensitivity boundaries, and break-even trade-offs
          </p>
        </div>

        <ScenarioSelector
          selectedScenario={selectedScenario}
          onSelectScenario={setSelectedScenario}
        />
      </div>

      {/* Prominent Scenario Assumption Notice */}
      <div className="p-3.5 rounded bg-slate-50 border border-slate-200 text-xs text-slate-700 space-y-1">
        <span className="font-semibold text-slate-900 uppercase tracking-wider font-mono text-[11px]">
          Illustrative Scenario Cost Assumptions
        </span>
        <p className="text-slate-700 leading-relaxed font-sans">
          All financial quantities (C_PM, C_CM, C_DT, C_PL) are explicit scenario assumptions designed for comparative decision-support benchmarking, not empirical measurements from the PRONOSTIA test rig.
        </p>
      </div>

      {/* Scenario Cost Parameters Data Strip */}
      <DataStrip items={scenarioStrip} />

      {/* Policy Cost Benchmark Chart */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
        <div className="flex items-center justify-between pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Total Realized Cost Comparison across 11 Test Bearings
            </h3>
            <p className="text-[11px] text-slate-700">
              Evaluated under {currentScenario.name} (${currentScenario.total_planned_cost} planned vs ${currentScenario.total_unplanned_cost} unplanned)
            </p>
          </div>
          <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
            AI Engine: 82.6% Cost Reduction vs RTF
          </span>
        </div>

        <PolicyComparisonChart policies={filteredPolicies} />
      </div>

      {/* Baseline Policy Comparison Table */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
        <div className="pb-2 border-b border-slate-100">
          <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
            Detailed Policy Benchmarks ({currentScenario.name})
          </h3>
          <p className="text-[11px] text-slate-700 mt-0.5">
            Sequential evaluation over 16,706 timestamps on 11 external test bearings
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono tech-table">
            <thead>
              <tr>
                <th>Maintenance Policy</th>
                <th>Total Realized Cost</th>
                <th>Avg Cost / Bearing</th>
                <th>Failures Incurred</th>
                <th>Cost Reduction vs RTF</th>
                <th>Cost Reduction vs AI</th>
              </tr>
            </thead>
            <tbody>
              {filteredPolicies.map((p) => {
                const isAI = p.policy.includes("AI");
                return (
                  <tr key={p.policy} className={isAI ? "bg-blue-50/60 font-semibold" : ""}>
                    <td className="text-slate-900 font-bold">
                      {p.policy.replace(/_/g, " ")}
                    </td>
                    <td className="font-bold text-slate-900">${p.total_realized_cost.toLocaleString()}</td>
                    <td>${p.average_cost_per_bearing.toFixed(2)}</td>
                    <td>
                      {p.failures_count === 0 ? (
                        <span className="text-emerald-700 font-medium">0 failures</span>
                      ) : (
                        <span className="text-red-700 font-bold">{p.failures_count} failures</span>
                      )}
                    </td>
                    <td className="text-emerald-700 font-bold">{p.cost_reduction_vs_RTF_percent.toFixed(1)}%</td>
                    <td className="text-slate-700">
                      {p.cost_reduction_vs_Always_Early_percent === 0 && !isAI ? "0.0% (Equal Cost)" : `${p.cost_reduction_vs_Always_Early_percent.toFixed(1)}%`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2D Sensitivity Heatmap & Break-Even Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Sensitivity Heatmap */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              2D Sensitivity Decision Boundary
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Preventive Cost (C_PM) × Failure Consequence Multiplier
            </p>
          </div>

          <SensitivityHeatmap data={sensitivityData.sensitivity_grid} />
        </div>

        {/* Break-Even Explanation & Invariants */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Economic Break-Even Mechanics
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Theoretical indifference threshold derivation
            </p>
          </div>

          <div className="space-y-2.5 text-xs text-slate-700 leading-relaxed font-sans">
            <p>
              The <strong>Critical Failure Probability (p*)</strong> defines the risk indifference boundary where continuing operation equals the expected cost of immediate planned intervention:
            </p>
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200 text-center font-mono text-xs text-slate-900 font-semibold">
              p* = C_planned / C_unplanned = (C_PM + C_DT · T_PM) / (C_CM + C_DT · T_CM + C_PL)
            </div>
            <ul className="space-y-2 text-xs text-slate-700">
              <li className="flex items-start gap-2">
                <span className="text-slate-900 font-mono font-bold">1.</span>
                <span><strong>High Failure Consequence (p* ≤ 16.7%):</strong> Planned maintenance is cheap relative to catastrophic damage; the engine triggers conservative intervention early.</span>
              </li>
              <li className="flex items-start gap-2">
                <span className="text-slate-900 font-mono font-bold">2.</span>
                <span><strong>Low Failure Consequence (p* ≥ 40%):</strong> Failure penalties are small; the engine rationally delays maintenance until significant physical deterioration is confirmed.</span>
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
