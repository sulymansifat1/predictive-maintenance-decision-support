"use client";

import React from "react";

interface ScenarioSelectorProps {
  selectedScenario: string;
  onSelectScenario: (scenario: string) => void;
}

const SCENARIOS = [
  { id: "Low_Consequence", name: "Low Consequence", pStar: "29.2%" },
  { id: "Medium_Consequence", name: "Medium Consequence (Baseline)", pStar: "16.7%" },
  { id: "High_Consequence", name: "High Consequence", pStar: "13.8%" },
];

export default function ScenarioSelector({
  selectedScenario,
  onSelectScenario,
}: ScenarioSelectorProps) {
  return (
    <div className="flex items-center gap-1.5 bg-white p-1 rounded border border-slate-200 shadow-subtle">
      <span className="px-2 text-xs text-slate-700 font-mono font-medium">
        Cost Scenario:
      </span>
      <div className="flex items-center gap-1">
        {SCENARIOS.map((sc) => {
          const isActive = selectedScenario === sc.id;
          return (
            <button
              key={sc.id}
              onClick={() => onSelectScenario(sc.id)}
              className={`px-2.5 py-1 rounded text-xs font-mono transition-colors ${
                isActive
                  ? "bg-slate-900 text-white font-semibold"
                  : "text-slate-700 hover:text-slate-900 hover:bg-slate-100"
              }`}
            >
              {sc.name.split(" ")[0]}
            </button>
          );
        })}
      </div>
    </div>
  );
}
