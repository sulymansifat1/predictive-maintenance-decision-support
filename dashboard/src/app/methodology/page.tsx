"use client";

import React from "react";
import { ArrowDown } from "lucide-react";
import { getMethodologyMetadata } from "@/lib/dataLoader";

export default function MethodologyPage() {
  const meta = getMethodologyMetadata();
  const stages = meta.pipeline_stages || [];
  const guardrails = meta.claim_guardrails || [];
  const dataset = meta.dataset_info || {};

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle">
        <h1 className="text-base font-bold text-slate-900 tracking-tight">Research Methodology &amp; Governance</h1>
        <p className="text-xs text-slate-700 mt-0.5">
          Mathematical architecture, signal processing pipeline, and scientific guardrails
        </p>
      </div>

      {/* End-to-End Pipeline Flowchart */}
      <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-4">
        <div className="pb-2 border-b border-slate-100">
          <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
            System Architecture &amp; Processing Pipeline
          </h3>
          <p className="text-[11px] text-slate-700 mt-0.5">
            Modular, leakage-free processing stages from raw acceleration to optimal maintenance decision
          </p>
        </div>

        <div className="space-y-2">
          {stages.map((st, idx) => (
            <div key={st.stage_id}>
              <div className="p-3.5 rounded bg-slate-50 border border-slate-200 flex items-start gap-3.5 hover:bg-slate-100/50 transition-colors">
                <div className="w-7 h-7 rounded bg-slate-900 text-white flex items-center justify-center font-mono font-bold text-xs shrink-0 shadow-subtle">
                  0{st.stage_id}
                </div>
                <div className="flex-1">
                  <h4 className="text-xs font-bold text-slate-900 font-mono">{st.name}</h4>
                  <p className="text-xs text-slate-700 mt-0.5 leading-relaxed font-sans">{st.description}</p>
                </div>
              </div>
              {idx < stages.length - 1 && (
                <div className="flex justify-center my-1 text-slate-400">
                  <ArrowDown className="w-3.5 h-3.5" />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Dataset Protocols & Scientific Guardrails */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Dataset & Quarantine Protocol */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Dataset &amp; Quarantine Protocol
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Strict isolation between development and evaluation cohorts
            </p>
          </div>

          <div className="space-y-2 text-xs font-mono text-slate-700">
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700 text-[11px]">Benchmark Dataset:</span>
              <div className="text-slate-900 font-semibold mt-0.5">{dataset.name}</div>
            </div>
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700 text-[11px]">Development Cohort:</span>
              <div className="text-slate-900 font-semibold mt-0.5">{dataset.development_cohort}</div>
            </div>
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700 text-[11px]">External Evaluation Cohort:</span>
              <div className="text-slate-900 font-semibold mt-0.5">{dataset.external_evaluation_cohort}</div>
            </div>
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-700 text-[11px]">Quarantine Rule:</span>
              <div className="text-slate-900 mt-0.5 font-sans">{dataset.quarantine_rule}</div>
            </div>
          </div>
        </div>

        {/* Claim Guardrails & Limitations */}
        <div className="p-4 rounded bg-white border border-slate-200 shadow-subtle space-y-3">
          <div className="pb-2 border-b border-slate-100">
            <h3 className="text-xs font-bold text-slate-900 uppercase font-mono">
              Scientific Claim Guardrails
            </h3>
            <p className="text-[11px] text-slate-700 mt-0.5">
              Explicit boundaries of research conclusions
            </p>
          </div>

          <ul className="space-y-2 text-xs text-slate-700 leading-relaxed font-sans">
            {guardrails.map((g, idx) => (
              <li key={idx} className="p-2.5 rounded bg-slate-50 border border-slate-200 flex items-start gap-2">
                <span className="text-slate-900 font-bold font-mono">•</span>
                <span>{g}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
