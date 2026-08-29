import React from "react";
import { AlertTriangle, AlertCircle, CheckCircle } from "lucide-react";

interface StatusBadgeProps {
  action: string;
  size?: "sm" | "md" | "lg";
}

export default function StatusBadge({ action, size = "md" }: StatusBadgeProps) {
  let badgeClasses = "bg-slate-100 text-slate-800 border-slate-300";
  let dotColor = "bg-slate-500";
  let label = action;
  let isCritical = false;
  let isWarning = false;

  if (action === "Maintain_Now") {
    badgeClasses = "bg-red-100 text-red-900 border-2 border-red-500 font-extrabold shadow-sm";
    dotColor = "bg-red-600";
    label = "MAINTAIN NOW (CRITICAL)";
    isCritical = true;
  } else if (action === "Maintain_Later" || action.startsWith("Maintain_Later")) {
    badgeClasses = "bg-amber-100 text-amber-900 border-2 border-amber-500 font-bold shadow-sm";
    dotColor = "bg-amber-600";
    label = action.replace(/_/g, " ").toUpperCase();
    isWarning = true;
  } else if (action === "Continue_Operation") {
    badgeClasses = "bg-emerald-50 text-emerald-800 border border-emerald-300 font-semibold";
    dotColor = "bg-emerald-600";
    label = "Continue Operation";
  }

  const sizeClasses = {
    sm: "text-[10px] px-2 py-0.5 gap-1.5",
    md: "text-xs px-3 py-1 gap-2",
    lg: "text-sm px-4 py-1.5 gap-2.5",
  }[size];

  return (
    <span className={`inline-flex items-center rounded tracking-tight font-mono uppercase ${sizeClasses} ${badgeClasses}`}>
      <span className="relative flex h-2 w-2">
        {isCritical && (
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-75" />
        )}
        {isWarning && (
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-amber-400 opacity-75" />
        )}
        <span className={`relative inline-flex rounded-full h-2 w-2 ${dotColor}`} />
      </span>
      <span>{label}</span>
    </span>
  );
}
