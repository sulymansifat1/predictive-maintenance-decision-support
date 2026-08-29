"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Activity,
  Timer,
  CheckCircle2,
  TrendingDown,
  LineChart,
  BookOpen,
  X,
} from "lucide-react";
import Logo from "@/components/brand/Logo";

const NAV_ITEMS = [
  { name: "Overview", href: "/", icon: LayoutDashboard },
  { name: "Bearing Health", href: "/health", icon: Activity },
  { name: "RUL Prediction", href: "/rul", icon: Timer },
  { name: "Maintenance Decision", href: "/decision", icon: CheckCircle2, highlight: true },
  { name: "Economic Analysis", href: "/economics", icon: TrendingDown },
  { name: "Model Evaluation", href: "/evaluation", icon: LineChart },
  { name: "Research Methodology", href: "/methodology", icon: BookOpen },
];

interface SidebarProps {
  isOpen?: boolean;
  onClose?: () => void;
}

export default function Sidebar({ isOpen, onClose }: SidebarProps) {
  const pathname = usePathname();

  return (
    <>
      {/* Mobile Backdrop Overlay */}
      {isOpen && (
        <div
          onClick={onClose}
          className="fixed inset-0 bg-slate-900/30 backdrop-blur-sm z-40 lg:hidden"
        />
      )}

      <aside
        className={`fixed top-0 bottom-0 left-0 z-50 w-64 bg-white border-r border-slate-200 flex flex-col shrink-0 transition-transform duration-200 lg:static lg:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        }`}
      >
        {/* Brand Header */}
        <div className="p-4 border-b border-slate-100 flex items-center justify-between">
          <Logo size={24} />
          {onClose && (
            <button
              onClick={onClose}
              className="lg:hidden p-1 rounded text-slate-400 hover:text-slate-700 hover:bg-slate-100"
              aria-label="Close sidebar"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto">
          <div className="px-2.5 pb-2 text-[10px] font-bold uppercase tracking-wider text-slate-700 font-mono">
            Navigation Rail
          </div>
          {NAV_ITEMS.map((item) => {
            const isActive = pathname === item.href;
            const Icon = item.icon;

            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={onClose}
                className={`flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium transition-colors ${
                  isActive
                    ? "bg-slate-900 text-white font-semibold shadow-subtle"
                    : "text-slate-700 hover:text-slate-900 hover:bg-slate-100"
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? "text-white" : "text-slate-700"}`} />
                <span>{item.name}</span>
                {item.highlight && !isActive && (
                  <span className="ml-auto w-1.5 h-1.5 rounded-full bg-blue-700" />
                )}
              </Link>
            );
          })}
        </nav>

        {/* System Metadata Footer */}
        <div className="p-3.5 border-t border-slate-100 bg-slate-50 text-[11px] font-mono space-y-1.5">
          <div className="flex items-center justify-between text-slate-700">
            <span>Benchmark Cohort</span>
            <span className="text-slate-900 font-semibold">PRONOSTIA (n=11)</span>
          </div>
          <div className="flex items-center justify-between text-slate-700">
            <span>Neural Regressor</span>
            <span className="text-slate-900 font-semibold">LSTM (W=60)</span>
          </div>
          <div className="flex items-center justify-between text-slate-700">
            <span>Research Pipeline</span>
            <span className="text-emerald-800 font-semibold">Locked</span>
          </div>
        </div>
      </aside>
    </>
  );
}
