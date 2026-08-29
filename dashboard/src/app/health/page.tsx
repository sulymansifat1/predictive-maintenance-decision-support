"use client";

import React, { useState } from "react";
import BearingSelector from "@/components/BearingSelector";
import HealthTrajectoryChart from "@/components/HealthTrajectoryChart";
import KPICard from "@/components/KPICard";
import { getBearingDetail } from "@/lib/dataLoader";

const FEATURES_INFO = [
  { id: "h_kurtosis", name: "Horizontal Kurtosis", desc: "4th normalized statistical moment sensitive to sharp, impulsive transient shock waves in early defect onset." },
  { id: "h_peak", name: "Horizontal Peak", desc: "Maximum absolute vibration amplitude indicative of gross surface spalling and mechanical impact." },
  { id: "h_p2p", name: "Horizontal Peak-to-Peak", desc: "Full dynamic range of horizontal acceleration excursion, tracking cyclical bearing cage vibration." },
  { id: "v_kurtosis", name: "Vertical Kurtosis", desc: "Vertical impulse measure capturing load-zone entry and exit shock events." },
  { id: "v_p2p", name: "Vertical Peak-to-Peak", desc: "Vertical excursion range reflecting asymmetric radial play and bearing race deterioration." },
  { id: "h_rms", name: "Horizontal RMS", desc: "Root-mean-square energy reflecting overall broadband structural vibration power." },
];

export default function HealthPage() {
  const [selectedBearing, setSelectedBearing] = useState<string>("Bearing1_3");
  const [activeFeature, setActiveFeature] = useState<string>("h_kurtosis");

  const bearingDetail = getBearingDetail(selectedBearing);
  const trajectory = bearingDetail?.trajectory || [];
  const lastPoint = trajectory[trajectory.length - 1];

  const currentHealth = lastPoint?.health_score ?? 1.0;
  const isCritical = currentHealth < 0.3;
  const isWarning = currentHealth >= 0.3 && currentHealth < 0.7;

  const healthStatusLabel = isCritical
    ? "Critical State"
    : isWarning
    ? "Degrading State"
    : "Healthy State";

  const kpiStatus: "critical" | "warning" | "success" = isCritical
    ? "critical"
    : isWarning
    ? "warning"
    : "success";

  const activeFeatObj = FEATURES_INFO.find((f) => f.id === activeFeature) || FEATURES_INFO[0];

  return (
    <div className="space-y-6">
      {/* Top Controls */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <div>
          <h1 className="text-base font-bold text-slate-900 tracking-tight">Bearing Health Monitoring</h1>
          <p className="text-xs text-slate-700 mt-0.5">
            Continuous Health Index (HI-B) degradation modeling across operational lifespan
          </p>
        </div>

        <BearingSelector
          selectedBearing={selectedBearing}
          onSelectBearing={setSelectedBearing}
        />
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <KPICard
          title="Current Health Score"
          value={lastPoint ? lastPoint.health_score.toFixed(4) : "Not available"}
          subtitle="HI-B Scale [0.00, 1.00]"
          status={kpiStatus}
        />
        <KPICard
          title="Operating Duration"
          value={bearingDetail ? `${bearingDetail.total_lifetime_hours.toFixed(2)}` : "Not available"}
          unit="hours"
          subtitle={`${bearingDetail?.total_measurements.toLocaleString()} snapshots`}
        />
        <KPICard
          title="Operational Condition"
          value={bearingDetail ? `${bearingDetail.condition.speed_rpm}` : "Not available"}
          unit="rpm"
          subtitle={`Radial Load: ${bearingDetail?.condition.load_N} N`}
        />
        <KPICard
          title="Health Status"
          value={healthStatusLabel}
          subtitle="Continuous HI-B Metric"
          status={kpiStatus}
        />
      </div>

      {/* Primary Chart: Health Indicator Degradation */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
        <div className="flex items-center justify-between pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Health Indicator (HI-B) vs. Operating Time
            </h3>
            <p className="text-[11px] text-slate-700">
              Computed via exponential distance: HI(t) = exp(-γ · d_Mahalanobis(t)), with γ=2.0
            </p>
          </div>
          <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-slate-100 text-slate-700 border border-slate-200">
            Fitted on Learning_set
          </span>
        </div>

        {bearingDetail && (
          <HealthTrajectoryChart data={bearingDetail.trajectory} bearingId={selectedBearing} />
        )}
      </div>

      {/* Feature Engineering Diagnostics & Methodology */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Interactive Feature Diagnostics */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Selected Vibration Features (6 Frozen Channels)
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Click a feature channel to view its physical diagnostic role
            </p>
          </div>

          <div className="grid grid-cols-2 gap-1.5 font-mono text-xs">
            {FEATURES_INFO.map((feat) => (
              <button
                key={feat.id}
                onClick={() => setActiveFeature(feat.id)}
                className={`p-2 rounded text-left border transition-colors ${
                  activeFeature === feat.id
                    ? "bg-blue-50 border-blue-300 text-blue-900 font-semibold"
                    : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100"
                }`}
              >
                {feat.name}
              </button>
            ))}
          </div>

          <div className="p-3 rounded bg-slate-50 border border-slate-200 space-y-1">
            <div className="text-xs font-bold text-slate-900 font-mono">
              {activeFeatObj.name}
            </div>
            <p className="text-xs text-slate-700 leading-relaxed">
              {activeFeatObj.desc}
            </p>
          </div>
        </div>

        {/* HI-B Construction Properties */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              HI-B Construction Properties
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Methodological guarantees for health estimation
            </p>
          </div>

          <ul className="text-xs text-slate-700 space-y-2.5 leading-relaxed font-sans">
            <li className="flex items-start gap-2">
              <span className="text-slate-900 font-bold font-mono">•</span>
              <span><strong>Training-Safe Transformation:</strong> Baseline statistics (μ₀, Σ₀) were fitted strictly on the healthy initial phase of the 6 development bearings.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-slate-900 font-bold font-mono">•</span>
              <span><strong>Monotonic Smoothing:</strong> Exponential damping maps high-variance vibration spikes into a smooth, monotonically declining health index.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-slate-900 font-bold font-mono">•</span>
              <span><strong>Quarantine Invariant:</strong> External test bearings are transformed using frozen training baselines without test-set leakage.</span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
}
