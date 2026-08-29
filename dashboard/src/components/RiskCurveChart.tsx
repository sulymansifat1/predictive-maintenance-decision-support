"use client";

import React from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from "recharts";
import type { TrajectoryPoint } from "@/lib/types";

interface RiskCurveChartProps {
  data: TrajectoryPoint[];
  criticalRiskPercent?: number;
}

export default function RiskCurveChart({
  data,
  criticalRiskPercent = 16.67,
}: RiskCurveChartProps) {
  if (!data || data.length === 0) {
    return <div className="p-8 text-center text-slate-500 font-mono text-xs">No risk trajectory data available.</div>;
  }

  return (
    <div className="w-full h-72">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 10, right: 25, left: 5, bottom: 15 }}>
          <defs>
            <linearGradient id="riskGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#dc2626" stopOpacity={0.4} />
              <stop offset="60%" stopColor="#ef4444" stopOpacity={0.12} />
              <stop offset="100%" stopColor="#f87171" stopOpacity={0.0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
          <XAxis
            dataKey="elapsed_hours"
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Operating Time (Hours)", position: "insideBottom", offset: -10, fill: "#475569", fontSize: 11 }}
          />
          <YAxis
            domain={[0, 100]}
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Failure Risk P(RUL ≤ 60m) (%)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }}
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
            formatter={(value: any, name: string) => [`${Number(value).toFixed(2)}%`, name]}
            labelFormatter={(label) => `Operating Time: ${Number(label).toFixed(2)} hours`}
          />
          <Legend wrapperStyle={{ paddingTop: "10px", fontSize: "11px", color: "#475569" }} />
          
          <ReferenceLine
            y={criticalRiskPercent}
            label={{ value: `Break-even Threshold p* = ${criticalRiskPercent.toFixed(1)}%`, fill: "#b91c1c", fontSize: 11, fontWeight: 700, position: "top" }}
            stroke="#dc2626"
            strokeDasharray="4 4"
            strokeWidth={2}
          />
          
          <Area
            type="monotone"
            dataKey="failure_risk_percent"
            name="Estimated Failure Risk (H=60m)"
            stroke="#dc2626"
            strokeWidth={2.5}
            fill="url(#riskGrad3D)"
            isAnimationActive={true}
            animationDuration={1600}
            activeDot={{ r: 5, stroke: "#991b1b", strokeWidth: 2, fill: "#ffffff" }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
