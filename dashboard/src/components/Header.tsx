"use client";

import { usePathname } from "next/navigation";
import { Menu } from "lucide-react";

const TITLE_MAP: Record<string, { title: string; subtitle: string }> = {
  "/": {
    title: "Executive Overview",
    subtitle: "Fleet-wide degradation status and policy benchmark summary",
  },
  "/health": {
    title: "Bearing Health Monitoring",
    subtitle: "Continuous health index (HI-B) and vibration feature progression",
  },
  "/rul": {
    title: "Remaining Useful Life (RUL) Prediction",
    subtitle: "2-Layer LSTM regression trajectories with 90% empirical uncertainty bounds",
  },
  "/decision": {
    title: "Maintenance Decision Engine",
    subtitle: "Risk-aware expected-cost minimization & candidate action trade-offs",
  },
  "/economics": {
    title: "Economic & Sensitivity Analysis",
    subtitle: "Cost consequence scenarios, 2D decision boundaries, and break-even thresholds",
  },
  "/evaluation": {
    title: "Model & Generalization Benchmark",
    subtitle: "Development LOBO cross-validation vs. blind external test set evaluation",
  },
  "/methodology": {
    title: "Research Methodology & Protocols",
    subtitle: "End-to-end signal processing, neural architecture, and claim guardrails",
  },
};

interface HeaderProps {
  onOpenMobileNav?: () => void;
}

export default function Header({ onOpenMobileNav }: HeaderProps) {
  const pathname = usePathname();
  const meta = TITLE_MAP[pathname] || {
    title: "Predictive Maintenance",
    subtitle: "Rolling Bearing Decision Support",
  };

  return (
    <header className="h-14 bg-white border-b border-slate-200 px-4 md:px-6 flex items-center justify-between sticky top-0 z-30">
      <div className="flex items-center gap-3">
        {onOpenMobileNav && (
          <button
            onClick={onOpenMobileNav}
            className="lg:hidden p-1.5 rounded text-slate-700 hover:text-slate-900 hover:bg-slate-100"
            aria-label="Open navigation menu"
          >
            <Menu className="w-4 h-4" />
          </button>
        )}
        <div>
          <h2 className="text-xs md:text-sm font-bold text-slate-900 tracking-tight font-mono uppercase">
            {meta.title}
          </h2>
          <p className="text-[10px] md:text-[11px] text-slate-700 hidden sm:block">
            {meta.subtitle}
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <div className="hidden sm:flex items-center gap-1.5 px-2 py-0.5 rounded bg-slate-50 border border-slate-200 text-[11px] font-mono text-slate-700">
          <span>Cohort:</span>
          <span className="font-semibold text-slate-900">External (n=11)</span>
        </div>
        <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-slate-50 border border-slate-200 text-[11px] font-mono text-slate-700">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-800" />
          <span className="font-semibold text-slate-900">Quarantine Safe</span>
        </div>
      </div>
    </header>
  );
}
