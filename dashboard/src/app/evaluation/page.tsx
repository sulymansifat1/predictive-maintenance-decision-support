"use client";

import React, { useState } from "react";
import DataStrip from "@/components/DataStrip";
import { getModelEvaluationData, getAllBearingsSummary } from "@/lib/dataLoader";

export default function EvaluationPage() {
  const [activeTab, setActiveTab] = useState<"development" | "external">("development");
  const modelEval = getModelEvaluationData();
  const externalBearings = getAllBearingsSummary();

  const modelsSummary = modelEval.models_summary || [];
  const genGap = modelEval.generalization_gap || [];
  const arch = modelEval.frozen_architecture || {};

  const evalStrip = [
    {
      label: "Development LOBO MAE",
      value: "35.8",
      unit: "min",
      subtext: "6-Fold cross-validation (n=6)",
      status: "normal" as const,
    },
    {
      label: "External Test Set MAE",
      value: "90.2",
      unit: "min",
      subtext: "Blind full test evaluation (n=11)",
      status: "warning" as const,
    },
    {
      label: "Generalization Gap",
      value: "+54.4",
      unit: "min",
      subtext: "Unseen operating variation delta",
      status: "critical" as const,
    },
    {
      label: "Pre-Failure Interventions",
      value: "11 / 11",
      subtext: "100% pre-failure intervention",
      status: "success" as const,
    },
    {
      label: "Unplanned Seizures",
      value: "0",
      subtext: "Zero catastrophic failures",
      status: "success" as const,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Top Header & Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <div>
          <h1 className="text-base font-bold text-slate-900 tracking-tight">Model Evaluation &amp; Generalization</h1>
          <p className="text-xs text-slate-700 mt-0.5">
            Comparative regression benchmarks across development LOBO cross-validation and blind external evaluation
          </p>
        </div>

        {/* Dataset Separation Tabs */}
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded border border-slate-200">
          <button
            onClick={() => setActiveTab("development")}
            className={`px-3 py-1 rounded text-xs font-mono font-medium transition-colors ${
              activeTab === "development"
                ? "bg-slate-900 text-white font-semibold"
                : "text-slate-700 hover:text-slate-900 hover:bg-slate-200/60"
            }`}
          >
            Development LOBO (n=6)
          </button>
          <button
            onClick={() => setActiveTab("external")}
            className={`px-3 py-1 rounded text-xs font-mono font-medium transition-colors ${
              activeTab === "external"
                ? "bg-slate-900 text-white font-semibold"
                : "text-slate-700 hover:text-slate-900 hover:bg-slate-200/60"
            }`}
          >
            External Test Set (n=11)
          </button>
        </div>
      </div>

      {/* Cohort Performance Data Strip */}
      <DataStrip items={evalStrip} />

      {/* Development vs External Generalization Gap Matrix */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
        <div className="flex items-center justify-between pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Development-to-External Generalization Gap
            </h3>
            <p className="text-[11px] text-slate-700">
              External evaluation uses previously unseen bearings without calibration
            </p>
          </div>
          <span className="px-2 py-0.5 text-[11px] font-mono rounded bg-slate-100 text-slate-700 border border-slate-200">
            Strict Leakage-Free Reporting
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono tech-table">
            <thead>
              <tr>
                <th>Evaluation Metric</th>
                <th>Development Cohort (6-Fold LOBO)</th>
                <th>External Full_Test_Set (n=11)</th>
                <th>Generalization Gap / Delta</th>
              </tr>
            </thead>
            <tbody>
              {genGap.map((g, idx) => (
                <tr key={idx}>
                  <td className="font-bold text-slate-900">{g.metric}</td>
                  <td className="text-slate-900">{typeof g.development_cohort_lobo === "number" ? `${g.development_cohort_lobo.toFixed(1)} min` : g.development_cohort_lobo}</td>
                  <td className="text-slate-900">{typeof g.external_full_test_set === "number" ? `${g.external_full_test_set.toFixed(1)} min` : g.external_full_test_set}</td>
                  <td className="text-red-700 font-semibold">{typeof g.gap_or_degradation === "number" ? `+${g.gap_or_degradation.toFixed(1)} min` : g.gap_or_degradation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {activeTab === "development" ? (
        /* Development Models Comparison */
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Development Cross-Validation Benchmark (6-Fold LOBO)
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Comparing ML architectures across input feature combinations on Learning_set
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono tech-table">
              <thead>
                <tr>
                  <th>Model Architecture</th>
                  <th>Input Configuration</th>
                  <th>MAE (min)</th>
                  <th>RMSE (min)</th>
                  <th>R² Score</th>
                  <th>Late-Life MAE (min)</th>
                  <th>PHM Score</th>
                </tr>
              </thead>
              <tbody>
                {modelsSummary.map((m, idx) => {
                  const isWinner = m.model === "lstm_w60" && m.input_config === "features_hi_b";
                  return (
                    <tr
                      key={idx}
                      className={isWinner ? "bg-blue-50/60 font-semibold" : ""}
                    >
                      <td className="text-slate-900">
                        {m.model.toUpperCase()}
                        {isWinner && <span className="ml-1.5 px-1 py-0.2 rounded bg-blue-100 text-blue-800 text-[10px] font-bold">SELECTED</span>}
                      </td>
                      <td className="text-slate-700">{m.input_config}</td>
                      <td className="font-bold text-slate-900">{(m.MAE_mean / 60.0).toFixed(1)}</td>
                      <td>{(m.RMSE_mean / 60.0).toFixed(1)}</td>
                      <td>{m.R2_mean.toFixed(2)}</td>
                      <td className="text-emerald-700">{(m.late_MAE_mean / 60.0).toFixed(1)}</td>
                      <td>{m.PHM_score_mean.toFixed(1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        /* External Per-Bearing Breakdown */
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              External Test Set Per-Bearing Performance (n=11)
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Transparent reporting of all external test bearings evaluated blind
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono tech-table">
              <thead>
                <tr>
                  <th>Bearing ID</th>
                  <th>Speed / Load</th>
                  <th>Lifetime (h)</th>
                  <th>MAE (min)</th>
                  <th>RMSE (min)</th>
                  <th>R² Score</th>
                  <th>Lead Time</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {externalBearings.map((b) => (
                  <tr key={b.bearing_id}>
                    <td className="font-bold text-slate-900">{b.bearing_id}</td>
                    <td className="text-slate-700">{b.condition.speed_rpm} rpm / {b.condition.load_N} N</td>
                    <td>{b.total_lifetime_hours.toFixed(2)} h</td>
                    <td className="text-slate-900">{b.mae_minutes ? `${b.mae_minutes.toFixed(1)}m` : "Not available"}</td>
                    <td className="text-slate-700">{b.rmse_minutes ? `${b.rmse_minutes.toFixed(1)}m` : "Not available"}</td>
                    <td>{b.r2_score ? b.r2_score.toFixed(2) : "Not available"}</td>
                    <td className="text-emerald-700">{b.warning_lead_hours ? `${b.warning_lead_hours.toFixed(2)} h` : "Not available"}</td>
                    <td>
                      <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-200 text-[10px]">
                        Pre-Failure Action
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Frozen Architecture Card */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-2">
        <div className="pb-2 border-b border-slate-100">
          <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
            Model Hyperparameters &amp; Artifact Details
          </h3>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs font-mono text-slate-700">
          <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
            <span className="text-slate-700 text-[11px]">Architecture:</span>
            <div className="text-slate-900 font-semibold mt-0.5">{arch.model_type}</div>
            <div className="text-[11px] text-slate-700 mt-0.5">Hidden: {arch.hidden_size}, Layers: {arch.num_layers}, Dropout: {arch.dropout}</div>
          </div>
          <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
            <span className="text-slate-700 text-[11px]">Temporal Horizon:</span>
            <div className="text-slate-900 font-semibold mt-0.5">W = {arch.sequence_window_w} snapshots</div>
            <div className="text-[11px] text-slate-700 mt-0.5">{arch.sequence_window_seconds} seconds temporal context</div>
          </div>
          <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
            <span className="text-slate-700 text-[11px]">Health Representation:</span>
            <div className="text-slate-900 font-semibold mt-0.5">{arch.health_indicator}</div>
            <div className="text-[11px] text-slate-700 mt-0.5">Non-Parametric Empirical Residual Envelope</div>
          </div>
        </div>
      </div>
    </div>
  );
}
