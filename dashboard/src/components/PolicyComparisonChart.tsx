"use client";

import React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  Cell,
} from "recharts";
import type { PolicyScenarioResult } from "@/lib/types";

interface PolicyComparisonChartProps {
  policies: PolicyScenarioResult[];
}

export default function PolicyComparisonChart({ policies }: PolicyComparisonChartProps) {
  if (!policies || policies.length === 0) {
    return <div className="p-8 text-center text-slate-500 font-mono text-xs">No policy data available.</div>;
  }

  const chartData = policies.map((p) => {
    let shortName = p.policy;
    if (p.policy === "AI_Decision_Engine_Risk_Aware") shortName = "AI Decision Engine";
    else if (p.policy === "Always_Maintain_Early_60m") shortName = "Always Early 60m";
    else if (p.policy === "Fixed_RUL_Threshold_30m") shortName = "Fixed RUL 30m";
    else if (p.policy === "Fixed_Time_2.0h") shortName = "Fixed Time 2.0h";
    else if (p.policy === "Run_to_Failure") shortName = "Run-to-Failure";

    return {
      policyName: shortName,
      totalCost: p.total_realized_cost,
      failures: p.failures_count,
      savingsVsRTF: p.cost_reduction_vs_RTF_percent,
      isAI: p.policy === "AI_Decision_Engine_Risk_Aware",
    };
  });

  return (
    <div className="w-full h-72">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={chartData} margin={{ top: 15, right: 25, left: 15, bottom: 20 }}>
          <defs>
            <linearGradient id="aiPolicyGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#34d399" />
              <stop offset="100%" stopColor="#059669" />
            </linearGradient>
            <linearGradient id="rtfGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f87171" />
              <stop offset="100%" stopColor="#dc2626" />
            </linearGradient>
            <linearGradient id="baselineGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#cbd5e1" />
              <stop offset="100%" stopColor="#64748b" />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
          <XAxis
            dataKey="policyName"
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
          />
          <YAxis
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Total Realized Cost ($)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }}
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
            formatter={(value: any, name: string) => {
              if (name === "Total Cost ($)") return [`$${Number(value).toLocaleString()}`, name];
              return [value, name];
            }}
          />
          <Legend wrapperStyle={{ paddingTop: "10px", fontSize: "11px", color: "#475569" }} />
          
          <Bar
            dataKey="totalCost"
            name="Total Cost ($)"
            radius={[4, 4, 0, 0]}
            isAnimationActive={true}
            animationDuration={1500}
          >
            {chartData.map((entry, index) => (
              <Cell
                key={`cell-${index}`}
                fill={
                  entry.isAI
                    ? "url(#aiPolicyGrad3D)"
                    : entry.policyName === "Run-to-Failure"
                    ? "url(#rtfGrad3D)"
                    : "url(#baselineGrad3D)"
                }
                stroke={entry.isAI ? "#047857" : entry.policyName === "Run-to-Failure" ? "#b91c1c" : "#475569"}
                strokeWidth={1}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
