"use client";

import React, { useState } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { ArrowRight } from "lucide-react";
import BearingSelector from "@/components/BearingSelector";
import StatusBadge from "@/components/StatusBadge";
import DataStrip from "@/components/DataStrip";
import RULTrajectoryChart from "@/components/RULTrajectoryChart";
import HealthTrajectoryChart from "@/components/HealthTrajectoryChart";
import { getAllBearingsSummary, getBearingDetail, getPolicyBenchmarks } from "@/lib/dataLoader";

// Dynamic import for Three.js 3D Bearing to prevent SSR issues
const Bearing3D = dynamic(() => import("@/components/visualization/Bearing3D"), {
  ssr: false,
  loading: () => (
    <div className="flex items-center justify-center h-[220px] w-full bg-slate-50/50">
      <div className="w-8 h-8 rounded-full border-2 border-slate-200 border-t-blue-600 animate-spin" />
    </div>
  ),
});

export default function OverviewPage() {
  const [selectedBearing, setSelectedBearing] = useState<string>("Bearing1_3");
  const summaryList = getAllBearingsSummary();
  const bearingDetail = getBearingDetail(selectedBearing);
  const policyData = getPolicyBenchmarks();

  const mediumPolicies = policyData.scenarios_comparison.filter(
    (p) => p.scenario === "Medium_Consequence"
  );
  const aiPolicy = mediumPolicies.find((p) => p.policy.includes("AI"));

  const lastPoint = bearingDetail?.trajectory[bearingDetail.trajectory.length - 1];

  const currentHealth = lastPoint?.health_score ?? 1.0;
  const isHealthCritical = Boolean(currentHealth < 0.3);
  const isHealthWarning = Boolean(currentHealth >= 0.3 && currentHealth < 0.7);
  const healthStatus: "critical" | "warning" | "success" = isHealthCritical
    ? "critical"
    : isHealthWarning
    ? "warning"
    : "success";

  const predRulMin = lastPoint?.predicted_rul_minutes ?? 100.0;
  const isRulCritical = Boolean(predRulMin < 30.0);

  const failRiskPct = lastPoint?.failure_risk_percent ?? 0.0;
  const isRiskCritical = Boolean(failRiskPct >= 16.7);

  // Structured Data Strip Items
  const telemetryStrip = [
    {
      label: "Predicted RUL",
      value: lastPoint?.predicted_rul_minutes !== undefined ? lastPoint.predicted_rul_minutes.toFixed(1) : "Not available",
      unit: "min",
      subtext: lastPoint ? `90% CI: [${lastPoint.uncertainty_lower_90_min.toFixed(0)}-${lastPoint.uncertainty_upper_90_min.toFixed(0)}m]` : undefined,
      status: isRulCritical ? ("critical" as const) : ("normal" as const),
    },
    {
      label: "Failure Risk",
      value: lastPoint?.failure_risk_percent !== undefined ? lastPoint.failure_risk_percent.toFixed(1) : "Not available",
      unit: "%",
      subtext: "Horizon H = 60 min",
      status: isRiskCritical ? ("critical" as const) : ("normal" as const),
    },
    {
      label: "Health Index (HI-B)",
      value: lastPoint?.health_score !== undefined ? lastPoint.health_score.toFixed(3) : "Not available",
      subtext: "Exponential distance",
      status: healthStatus,
    },
    {
      label: "Simulated Cost",
      value: lastPoint?.expected_cost !== undefined ? `$${lastPoint.expected_cost.toFixed(0)}` : "Not available",
      subtext: "At recommended action",
      status: "normal" as const,
    },
    {
      label: "Recommended Action",
      value: lastPoint?.recommended_action || "Continue_Operation",
      isAction: true,
      subtext: `Horizon: ${lastPoint?.recommended_maintenance_minutes.toFixed(0) || "0"}m`,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Spatial Editorial Hero */}
      <div className="bg-white border border-slate-200 rounded p-6 shadow-subtle grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        {/* Left: Product & Asset Context */}
        <div className="lg:col-span-7 space-y-4">
          <div>
            <div className="flex items-center gap-2 text-[11px] font-mono text-slate-700 uppercase tracking-wider">
              <span>PRONOSTIA Benchmark</span>
              <span>/</span>
              <span>External Test Set (n=11)</span>
            </div>
            <h1 className="text-2xl md:text-3xl font-extrabold text-slate-900 tracking-tight mt-1">
              Predictive Maintenance
            </h1>
            <p className="text-xs md:text-sm text-slate-700 mt-1 leading-relaxed">
              Risk-aware decision support and remaining useful life prognostics for rolling element bearings.
            </p>
          </div>

          {/* Active Asset Selector Bar */}
          <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-slate-100">
            <BearingSelector
              selectedBearing={selectedBearing}
              onSelectBearing={setSelectedBearing}
            />
            <div className="text-xs font-mono text-slate-700">
              <span className="text-slate-900 font-semibold">{bearingDetail?.condition.speed_rpm} rpm</span>
              {" · "}
              <span className="text-slate-900 font-semibold">{bearingDetail?.condition.load_N} N</span>
              {" · "}
              <span>{bearingDetail?.total_lifetime_hours.toFixed(2)}h operating duration</span>
            </div>
          </div>
        </div>

        {/* Right: 3D Rolling Bearing Hero Visualization */}
        <div className="lg:col-span-5 flex flex-col items-center justify-center relative bg-slate-50/50 border border-slate-100 rounded overflow-hidden">
          <div className="absolute top-2 left-2.5 text-[9px] font-mono text-slate-700 uppercase tracking-wider z-10">
            Bearing Kinematics // Interactive 3D Model
          </div>
          <Bearing3D height={220} speed={0.0025} />
        </div>
      </div>

      {/* Horizontal Telemetry Data Strip */}
      <DataStrip items={telemetryStrip} />

      {/* Primary Degradation & Prognostics Trajectories */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
                Health Indicator (HI-B) Degradation
              </h3>
              <p className="text-[11px] text-slate-700">Continuous degradation tracking metric</p>
            </div>
            <Link href="/health" className="text-xs text-blue-700 hover:text-blue-900 flex items-center gap-1 font-mono font-medium">
              <span>Features</span>
              <ArrowRight className="w-3 h-3" />
            </Link>
          </div>
          {bearingDetail && (
            <HealthTrajectoryChart data={bearingDetail.trajectory} bearingId={selectedBearing} />
          )}
        </div>

        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
                RUL Prediction &amp; 90% Empirical Uncertainty
              </h3>
              <p className="text-[11px] text-slate-700">2-Layer LSTM regressor vs ground truth</p>
            </div>
            <Link href="/rul" className="text-xs text-blue-700 hover:text-blue-900 flex items-center gap-1 font-mono font-medium">
              <span>Deep Dive</span>
              <ArrowRight className="w-3 h-3" />
            </Link>
          </div>
          {bearingDetail && (
            <RULTrajectoryChart data={bearingDetail.trajectory} bearingId={selectedBearing} />
          )}
        </div>
      </div>

      {/* Fleet Overview & Policy Benchmark Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Fleet Status Table */}
        <div className="lg:col-span-2 p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
                External Test Fleet Overview (n=11)
              </h3>
              <p className="text-[11px] text-slate-700">Sequential blind evaluation on held-out test cohort</p>
            </div>
            <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
              11/11 Pre-Failure Interventions
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono tech-table">
              <thead>
                <tr>
                  <th>Bearing</th>
                  <th>Condition</th>
                  <th>Lifetime</th>
                  <th>Trigger Elapsed</th>
                  <th>Lead Time</th>
                  <th>Decision</th>
                  <th>MAE</th>
                </tr>
              </thead>
              <tbody>
                {summaryList.map((b) => (
                  <tr
                    key={b.bearing_id}
                    onClick={() => setSelectedBearing(b.bearing_id)}
                    className={`cursor-pointer transition-colors ${
                      selectedBearing === b.bearing_id ? "bg-blue-50/60 font-semibold" : ""
                    }`}
                  >
                    <td className="font-bold text-slate-900">
                      {b.bearing_id}
                    </td>
                    <td className="text-slate-700">{b.condition.speed_rpm} rpm</td>
                    <td>{b.total_lifetime_hours.toFixed(2)} h</td>
                    <td className="text-blue-700">{b.trigger_elapsed_hours ? `${b.trigger_elapsed_hours.toFixed(2)} h` : "Not available"}</td>
                    <td className="text-emerald-700">{b.warning_lead_hours ? `${b.warning_lead_hours.toFixed(2)} h` : "Not available"}</td>
                    <td>
                      <StatusBadge action={b.latest_action} size="sm" />
                    </td>
                    <td className="text-slate-700">{b.mae_minutes ? `${b.mae_minutes.toFixed(1)}m` : "Not available"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Benchmark Economic Snapshot */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3 flex flex-col justify-between">
          <div>
            <div className="pb-2 border-b border-slate-100">
              <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
                Economic Impact Summary
              </h3>
              <p className="text-[11px] text-slate-700 mt-0.5">
                Medium Consequence Scenario Benchmark
              </p>
            </div>

            <div className="mt-3 space-y-2">
              <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
                <span className="text-[10px] text-slate-700 font-mono uppercase font-semibold">Cost Reduction vs RTF</span>
                <div className="text-xl font-bold text-emerald-800 font-mono mt-0.5">
                  {aiPolicy?.cost_reduction_vs_RTF_percent.toFixed(1)}%
                </div>
                <span className="text-[10px] text-slate-700 font-mono">Savings: $110,000 across 11 test bearings</span>
              </div>

              <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
                <span className="text-[10px] text-slate-700 font-mono uppercase font-semibold">Pre-Failure Interventions</span>
                <div className="text-xl font-bold text-slate-900 font-mono mt-0.5">11 / 11</div>
                <span className="text-[10px] text-slate-700 font-mono">0 catastrophic seizures incurred</span>
              </div>

              <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
                <span className="text-[10px] text-slate-700 font-mono uppercase font-semibold">Critical Risk Threshold (p*)</span>
                <div className="text-xl font-bold text-slate-900 font-mono mt-0.5">16.67%</div>
                <span className="text-[10px] text-slate-700 font-mono">C_planned / C_unplanned ratio</span>
              </div>
            </div>
          </div>

          <Link
            href="/decision"
            className="w-full py-2 px-3 rounded bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition-colors font-mono mt-3"
          >
            <span>Open Decision Engine</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      </div>
    </div>
  );
}
