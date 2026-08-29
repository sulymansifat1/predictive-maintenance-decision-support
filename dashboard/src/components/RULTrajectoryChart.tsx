"use client";

import React from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from "recharts";
import type { TrajectoryPoint } from "@/lib/types";

interface RULTrajectoryChartProps {
  data: TrajectoryPoint[];
  bearingId: string;
}

export default function RULTrajectoryChart({ data, bearingId }: RULTrajectoryChartProps) {
  if (!data || data.length === 0) {
    return <div className="p-8 text-center text-slate-500 font-mono text-xs">No trajectory data available.</div>;
  }

  // Pre-process for uncertainty band
  const chartData = data.map((d) => ({
    ...d,
    uncertainty_range: [d.uncertainty_lower_90_min, d.uncertainty_upper_90_min],
  }));

  return (
    <div className="w-full h-72">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={chartData} margin={{ top: 10, right: 25, left: 5, bottom: 15 }}>
          <defs>
            <linearGradient id="rulPredGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#d97706" stopOpacity={0.25} />
              <stop offset="100%" stopColor="#f59e0b" stopOpacity={0.0} />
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
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Remaining Useful Life (Minutes)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }}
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
              if (Array.isArray(value)) {
                return [`[${Number(value[0]).toFixed(1)} - ${Number(value[1]).toFixed(1)} min]`, name];
              }
              return [`${Number(value).toFixed(1)} min`, name];
            }}
            labelFormatter={(label) => `Operating Time: ${Number(label).toFixed(2)} hours`}
          />
          <Legend wrapperStyle={{ paddingTop: "10px", fontSize: "11px", color: "#475569" }} />

          {/* Critical Warning Line at RUL = 30 min */}
          <ReferenceLine
            y={30}
            stroke="#ef4444"
            strokeDasharray="4 4"
            strokeWidth={1.5}
            label={{ value: "Critical RUL (30 min)", position: "insideBottomRight", fill: "#dc2626", fontSize: 10, fontWeight: 700 }}
          />

          {/* 90% Uncertainty Envelope Area */}
          <Area
            type="monotone"
            dataKey="uncertainty_range"
            name="90% Empirical Uncertainty Envelope"
            stroke="none"
            fill="#94a3b8"
            fillOpacity={0.25}
            isAnimationActive={true}
            animationDuration={1500}
          />

          {/* Actual Ground Truth Line */}
          <Line
            type="monotone"
            dataKey="actual_rul_minutes"
            name="Actual Ground Truth RUL"
            stroke="#475569"
            strokeWidth={2}
            strokeDasharray="4 4"
            dot={false}
            isAnimationActive={true}
            animationDuration={1200}
          />

          {/* LSTM Predicted RUL Line */}
          <Line
            type="monotone"
            dataKey="predicted_rul_minutes"
            name="Predicted RUL (LSTM Regressor)"
            stroke="#d97706"
            strokeWidth={2.5}
            dot={false}
            isAnimationActive={true}
            animationDuration={1800}
            activeDot={{ r: 5, stroke: "#b45309", strokeWidth: 2, fill: "#ffffff" }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
