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

interface HealthTrajectoryChartProps {
  data: TrajectoryPoint[];
  bearingId: string;
}

export default function HealthTrajectoryChart({ data, bearingId }: HealthTrajectoryChartProps) {
  if (!data || data.length === 0) {
    return <div className="p-8 text-center text-slate-500 font-mono text-xs">No trajectory data available.</div>;
  }

  return (
    <div className="w-full h-72">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 10, right: 25, left: 5, bottom: 15 }}>
          <defs>
            {/* 3D Depth Gradient Surface */}
            <linearGradient id="healthGrad3D" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#2563eb" stopOpacity={0.35} />
              <stop offset="70%" stopColor="#3b82f6" stopOpacity={0.08} />
              <stop offset="100%" stopColor="#60a5fa" stopOpacity={0.0} />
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
            domain={[0, 1.05]}
            stroke="#94a3b8"
            tick={{ fill: "#475569", fontSize: 11 }}
            label={{ value: "Health Indicator (HI-B)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }}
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
              if (name === "Health Index (HI-B)") return [Number(value).toFixed(4), name];
              return [value, name];
            }}
            labelFormatter={(label) => `Operating Time: ${Number(label).toFixed(2)} hours`}
          />
          <Legend wrapperStyle={{ paddingTop: "10px", fontSize: "11px", color: "#475569" }} />
          
          {/* Warning & Critical Threshold References */}
          <ReferenceLine
            y={0.7}
            stroke="#f59e0b"
            strokeDasharray="4 4"
            strokeWidth={1.5}
            label={{ value: "Warning (0.70)", position: "insideTopRight", fill: "#d97706", fontSize: 10, fontWeight: 600 }}
          />
          <ReferenceLine
            y={0.3}
            stroke="#ef4444"
            strokeDasharray="4 4"
            strokeWidth={1.5}
            label={{ value: "Critical (0.30)", position: "insideTopRight", fill: "#dc2626", fontSize: 10, fontWeight: 700 }}
          />

          <Area
            type="monotone"
            dataKey="health_score"
            name="Health Index (HI-B)"
            stroke="#2563eb"
            strokeWidth={2.5}
            fill="url(#healthGrad3D)"
            isAnimationActive={true}
            animationDuration={1500}
            activeDot={{ r: 5, stroke: "#1d4ed8", strokeWidth: 2, fill: "#ffffff" }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
