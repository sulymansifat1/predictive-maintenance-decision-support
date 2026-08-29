"use client";

import React, { useState } from "react";
import BearingSelector from "@/components/BearingSelector";
import RULTrajectoryChart from "@/components/RULTrajectoryChart";
import DataStrip from "@/components/DataStrip";
import { getBearingDetail } from "@/lib/dataLoader";

export default function RULPage() {
  const [selectedBearing, setSelectedBearing] = useState<string>("Bearing1_3");
  const bearingDetail = getBearingDetail(selectedBearing);
  const trajectory = bearingDetail?.trajectory || [];
  const lastPoint = trajectory[trajectory.length - 1];
  const metrics = bearingDetail?.metrics;

  const predRul = lastPoint?.predicted_rul_minutes ?? 100.0;
  const isRulCritical = Boolean(predRul < 30.0);

  const metricStrip = [
    {
      label: "Predicted RUL",
      value: lastPoint ? lastPoint.predicted_rul_minutes.toFixed(1) : "Not available",
      unit: "min",
      subtext: `Actual RUL: ${lastPoint ? lastPoint.actual_rul_minutes.toFixed(1) : "N/A"} min`,
      status: isRulCritical ? ("critical" as const) : ("normal" as const),
    },
    {
      label: "Mean Absolute Error",
      value: metrics?.mae_minutes ? metrics.mae_minutes.toFixed(1) : "Not available",
      unit: "min",
      subtext: "Lifetime Mean Absolute Error",
      status: "normal" as const,
    },
    {
      label: "Root Mean Squared Error",
      value: metrics?.rmse_minutes ? metrics.rmse_minutes.toFixed(1) : "Not available",
      unit: "min",
      subtext: "Penalizes Large Deviations",
      status: "normal" as const,
    },
    {
      label: "PHM 2012 Score",
      value: metrics?.phm_score ? metrics.phm_score.toFixed(1) : "Not available",
      subtext: "Asymmetric Late-Penalty",
      status: "normal" as const,
    },
    {
      label: "Uncertainty Envelope",
      value: "90%",
      subtext: lastPoint ? `[${lastPoint.uncertainty_lower_90_min.toFixed(0)}-${lastPoint.uncertainty_upper_90_min.toFixed(0)}m]` : "q05 - q95",
      status: "normal" as const,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Top Header & Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <div>
          <h1 className="text-base font-bold text-slate-900 tracking-tight">Remaining Useful Life (RUL) Prediction</h1>
          <p className="text-xs text-slate-700 mt-0.5">
            2-Layer LSTM regression model with empirical non-parametric uncertainty quantification
          </p>
        </div>

        <BearingSelector
          selectedBearing={selectedBearing}
          onSelectBearing={setSelectedBearing}
        />
      </div>

      {/* Elegant Horizontal Metric Rail */}
      <DataStrip items={metricStrip} />

      {/* Primary Chart: Actual vs Predicted RUL with Uncertainty Band */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
        <div className="flex items-center justify-between pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              RUL Trajectory with 90% Empirical Uncertainty Envelope
            </h3>
            <p className="text-[11px] text-slate-700">
              Uncertainty intervals constructed from training fold predictive residual error quantiles [q05, q95]
            </p>
          </div>
          <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-slate-100 text-slate-700 border border-slate-200">
            LSTM Model (W=60 snapshots)
          </span>
        </div>

        {bearingDetail && (
          <RULTrajectoryChart data={bearingDetail.trajectory} bearingId={selectedBearing} />
        )}
      </div>

      {/* Explanatory Panel: Interpretation Guide & Frozen Architecture */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              RUL Interpretation Guide
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Engineering context and uncertainty semantics
            </p>
          </div>

          <div className="text-xs text-slate-700 space-y-2.5 leading-relaxed">
            <p>
              The <strong>Predicted RUL</strong> represents the model&apos;s expected time remaining before catastrophic physical seizure under the current operating regime.
            </p>
            <p>
              The shaded <strong>90% Uncertainty Envelope</strong> provides a statistical confidence range based on empirical errors observed during development.
            </p>
            <div className="p-2.5 rounded bg-amber-50/50 border border-amber-200 text-[11px] text-amber-900 font-mono">
              <strong>Methodological Note:</strong> Predictions are statistical estimates derived from vibration patterns. They do not constitute guaranteed exact timestamps of physical failure.
            </div>
          </div>
        </div>

        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Frozen Model Architecture
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Verified PyTorch neural regressor hyperparameters
            </p>
          </div>

          <div className="space-y-1.5 text-xs font-mono text-slate-700">
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Model Type:</span>
              <span className="text-slate-900 font-semibold">2-Layer PyTorch LSTM Regressor</span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Sliding Window (W):</span>
              <span className="text-slate-900">60 snapshots (10.0 minutes)</span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Hidden Units / Dropout:</span>
              <span className="text-slate-900">64 units / 0.20 dropout</span>
            </div>
            <div className="flex justify-between p-2 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700">Input Channels:</span>
              <span className="text-slate-900">6 Vibration Features + HI-B (7D)</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
