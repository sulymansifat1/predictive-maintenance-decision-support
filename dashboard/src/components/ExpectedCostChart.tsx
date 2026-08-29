"use client";

import React from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  Cell,
} from "recharts";

interface ExpectedCostChartProps {
  candidateCosts: Record<string, number>;
  recommendedAction: string;
}

export default function ExpectedCostChart({
  candidateCosts,
  recommendedAction,
}: ExpectedCostChartProps) {
  if (!candidateCosts || Object.keys(candidateCosts).length === 0) {
    return <div className="p-8 text-center text-slate-500 font-mono text-xs">No candidate cost data available.</div>;
  }

  // Parse candidate costs into structured points
  const data = Object.entries(candidateCosts).map(([actionKey, cost]) => {
    let timingLabel = "0m";
    let isOptimum = false;
    
    if (actionKey.includes("@")) {
      const parts = actionKey.split("@");
      timingLabel = parts[1];
    } else if (actionKey.includes("Now")) {
      timingLabel = "Now (0m)";
    } else if (actionKey.includes("Continue")) {
      timingLabel = "Continue (60m)";
    }

    if (actionKey.startsWith(recommendedAction) || (recommendedAction === "Maintain_Now" && timingLabel.includes("0m"))) {
      isOptimum = true;
    }

    return {
      actionKey,
      timingLabel,
      expectedCost: Math.round(cost * 100) / 100,
      isOptimum,
    };
  });

  return (
    <div className="w-full h-72">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 15, right: 25, left: 10, bottom: 20 }}>
          <defs>
            {/* 3D Depth Gradients for Bars */}
            <linearGradient id="optimumBarGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#34d399" />
              <stop offset="100%" stopColor="#059669" />
            </linearGradient>
            <linearGradient id="altBarGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#cbd5e1" />
              <stop offset="100%" stopColor="#94a3b8" />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
          <XAxis
            dataKey="timingLabel"
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Candidate Maintenance Planning Horizon", position: "insideBottom", offset: -10, fill: "#475569", fontSize: 11 }}
          />
          <YAxis
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Expected Total Cost ($)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "#ffffff",
              borderColor: "#cbd5e1",
              borderRadius: "0.375rem",
              fontSize: "11px",
              color: "#0f172a",
              boxShadow: "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)",
            }}
            formatter={(value: any) => [`$${Number(value).toFixed(2)}`, "Simulated Expected Cost"]}
          />
          <Legend wrapperStyle={{ paddingTop: "10px", fontSize: "11px", color: "#475569" }} />
          
          <Bar
            dataKey="expectedCost"
            name="Candidate Action Expected Cost"
            radius={[4, 4, 0, 0]}
            isAnimationActive={true}
            animationDuration={1500}
          >
            {data.map((entry, index) => (
              <Cell
                key={`cell-${index}`}
                fill={entry.isOptimum ? "url(#optimumBarGrad3D)" : "url(#altBarGrad3D)"}
                stroke={entry.isOptimum ? "#047857" : "#64748b"}
                strokeWidth={1.5}
              />
            ))}
          </Bar>
          <Line
            type="monotone"
            dataKey="expectedCost"
            name="Expected Cost Curve"
            stroke="#2563eb"
            strokeWidth={2.25}
            dot={{ r: 4, fill: "#1e3a8a", stroke: "#ffffff", strokeWidth: 1.5 }}
            isAnimationActive={true}
            animationDuration={1800}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
