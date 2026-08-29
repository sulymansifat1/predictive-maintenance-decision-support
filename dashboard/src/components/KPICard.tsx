import React from "react";
import { LucideIcon } from "lucide-react";

interface KPICardProps {
  title: string;
  value: string | number;
  unit?: string;
  subtitle?: string;
  icon?: LucideIcon;
  status?: "normal" | "warning" | "critical" | "success";
  trend?: string;
}

export default function KPICard({
  title,
  value,
  unit,
  subtitle,
  icon: Icon,
  status = "normal",
  trend,
}: KPICardProps) {
  const statusBorder = {
    normal: "border-slate-200",
    warning: "border-amber-300 bg-amber-50/20",
    critical: "border-red-300 bg-red-50/20",
    success: "border-emerald-300 bg-emerald-50/20",
  }[status];

  const statusValColor = {
    normal: "text-slate-900",
    warning: "text-amber-800",
    critical: "text-red-800",
    success: "text-emerald-800",
  }[status];

  return (
    <div className={`p-3.5 rounded bg-white border ${statusBorder} shadow-subtle flex flex-col justify-between`}>
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-semibold text-slate-700 uppercase tracking-wider font-mono">
          {title}
        </span>
        {Icon && <Icon className="w-3.5 h-3.5 text-slate-400" />}
      </div>

      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={`text-xl font-bold tracking-tight font-mono ${statusValColor}`}>
          {value !== null && value !== undefined ? value : "Not available"}
        </span>
        {unit && <span className="text-xs text-slate-700 font-mono font-medium">{unit}</span>}
      </div>

      {(subtitle || trend) && (
        <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-700 font-mono border-t border-slate-100 pt-1.5">
          <span>{subtitle}</span>
          {trend && <span className="font-semibold text-slate-700">{trend}</span>}
        </div>
      )}
    </div>
  );
}
