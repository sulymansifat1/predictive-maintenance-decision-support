import React from "react";
import StatusBadge from "./StatusBadge";
import { AlertCircle, AlertTriangle } from "lucide-react";

export interface DataStripItem {
  label: string;
  value: string | number;
  unit?: string;
  subtext?: string;
  isAction?: boolean;
  status?: "normal" | "warning" | "critical" | "success";
}

interface DataStripProps {
  items: DataStripItem[];
  className?: string;
}

export default function DataStrip({ items, className = "" }: DataStripProps) {
  return (
    <div className={`w-full bg-white border border-slate-200 rounded divide-y sm:divide-y-0 sm:divide-x divide-slate-200 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 shadow-subtle overflow-hidden ${className}`}>
      {items.map((item, idx) => {
        const valColor = {
          normal: "text-slate-900",
          warning: "text-amber-900 font-extrabold",
          critical: "text-red-900 font-extrabold",
          success: "text-emerald-800 font-bold",
        }[item.status || "normal"];

        const containerBg = {
          normal: "bg-white hover:bg-slate-50/60",
          warning: "bg-amber-50/90 border-l-4 border-l-amber-500",
          critical: "bg-red-50/90 border-l-4 border-l-red-500 shadow-inner",
          success: "bg-emerald-50/30",
        }[item.status || "normal"];

        return (
          <div key={idx} className={`p-3.5 flex flex-col justify-between transition-all ${containerBg}`}>
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-bold text-slate-600 uppercase tracking-wider font-mono">
                {item.label}
              </span>
              {item.status === "critical" && (
                <span className="flex items-center gap-1 text-[9px] font-mono font-bold text-red-700 bg-red-100 px-1.5 py-0.5 rounded">
                  <AlertCircle className="w-3 h-3 text-red-600" />
                  ALERT
                </span>
              )}
              {item.status === "warning" && (
                <span className="flex items-center gap-1 text-[9px] font-mono font-bold text-amber-700 bg-amber-100 px-1.5 py-0.5 rounded">
                  <AlertTriangle className="w-3 h-3 text-amber-600" />
                  WARN
                </span>
              )}
            </div>

            <div className="mt-2 flex items-baseline gap-1">
              {item.isAction ? (
                <StatusBadge action={String(item.value)} size="md" />
              ) : (
                <>
                  <span className={`text-2xl font-extrabold tracking-tight font-mono tabular-nums ${valColor}`}>
                    {item.value !== null && item.value !== undefined ? item.value : "Not available"}
                  </span>
                  {item.unit && <span className="text-xs text-slate-600 font-mono font-semibold ml-0.5">{item.unit}</span>}
                </>
              )}
            </div>

            {item.subtext && (
              <span className="text-[10px] text-slate-600 font-mono mt-1.5 truncate font-medium">
                {item.subtext}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
