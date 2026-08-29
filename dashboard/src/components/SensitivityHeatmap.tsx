"use client";

import React from "react";
import type { SensitivityGridItem } from "@/lib/types";

interface SensitivityHeatmapProps {
  data: SensitivityGridItem[];
}

export default function SensitivityHeatmap({ data }: SensitivityHeatmapProps) {
  if (!data || data.length === 0) {
    return <div className="p-8 text-center text-slate-700 font-mono text-xs">No sensitivity data available.</div>;
  }

  // Unique PM costs and penalty multipliers
  const pmCosts = Array.from(new Set(data.map((d) => d.C_PM))).sort((a, b) => a - b);
  const penalties = Array.from(new Set(data.map((d) => d.penalty_multiplier))).sort((a, b) => a - b);

  return (
    <div className="overflow-x-auto">
      <div className="min-w-[480px]">
        <div className="grid grid-cols-6 gap-1 text-center font-mono text-[11px]">
          <div className="p-2 text-slate-700 font-semibold bg-slate-100 rounded border border-slate-200">
            C_PM \ Penalty
          </div>
          {penalties.slice(0, 5).map((p) => (
            <div key={p} className="p-2 text-slate-700 font-medium bg-slate-100 rounded border border-slate-200">
              {p.toFixed(1)}x
            </div>
          ))}
        </div>

        <div className="space-y-1 mt-1">
          {pmCosts.slice(0, 6).map((c_pm) => (
            <div key={c_pm} className="grid grid-cols-6 gap-1 text-center font-mono text-xs">
              <div className="p-2 text-slate-700 bg-slate-100 rounded font-medium border border-slate-200 flex items-center justify-center">
                ${c_pm}
              </div>
              {penalties.slice(0, 5).map((p) => {
                const cell = data.find((d) => d.C_PM === c_pm && d.penalty_multiplier === p);
                const isMaintainNow = cell?.recommended_action === "Maintain_Now";

                return (
                  <div
                    key={`${c_pm}-${p}`}
                    className={`p-2 rounded border transition-colors flex flex-col items-center justify-center ${
                      isMaintainNow
                        ? "bg-red-50 border-red-200 text-red-900"
                        : "bg-emerald-50 border-emerald-200 text-emerald-900"
                    }`}
                    title={`C_PM: $${c_pm}, Penalty: ${p}x\nAction: ${cell?.recommended_action}\nExpected Cost: $${cell?.expected_total_cost?.toFixed(2)}`}
                  >
                    <span className="text-[10px] font-semibold tracking-tight">
                      {isMaintainNow ? "MAINTAIN" : "CONTINUE"}
                    </span>
                    <span className="text-[10px] text-slate-700 mt-0.5">
                      ${cell?.expected_total_cost?.toFixed(0) || "N/A"}
                    </span>
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        <div className="mt-3 flex items-center justify-between text-[11px] font-mono text-slate-700 border-t border-slate-100 pt-2">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded bg-emerald-100 border border-emerald-300" />
              <span>Continue Operation</span>
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded bg-red-100 border border-red-300" />
              <span>Maintain Now</span>
            </span>
          </div>
          <span>Evaluated at Predicted RUL = 30 min</span>
        </div>
      </div>
    </div>
  );
}
