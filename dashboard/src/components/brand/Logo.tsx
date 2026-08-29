import React from "react";

interface LogoProps {
  size?: number;
  className?: string;
  showText?: boolean;
}

export default function Logo({ size = 28, className = "", showText = true }: LogoProps) {
  return (
    <div className={`flex items-center gap-3 ${className}`}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 48 48"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="shrink-0"
      >
        {/* Outer Ring */}
        <circle cx="24" cy="24" r="22" stroke="#0f172a" strokeWidth="2.5" />
        <circle cx="24" cy="24" r="18" stroke="#cbd5e1" strokeWidth="1.5" strokeDasharray="2 2" />
        
        {/* Inner Ring */}
        <circle cx="24" cy="24" r="10" stroke="#0f172a" strokeWidth="2.5" />
        <circle cx="24" cy="24" r="5" fill="#0f172a" />
        
        {/* 8 Precision Rolling Elements */}
        <circle cx="24" cy="10" r="2.75" fill="#2563eb" />
        <circle cx="33.9" cy="14.1" r="2.75" fill="#0f172a" />
        <circle cx="38" cy="24" r="2.75" fill="#2563eb" />
        <circle cx="33.9" cy="33.9" r="2.75" fill="#0f172a" />
        <circle cx="24" cy="38" r="2.75" fill="#2563eb" />
        <circle cx="14.1" cy="33.9" r="2.75" fill="#0f172a" />
        <circle cx="10" cy="24" r="2.75" fill="#2563eb" />
        <circle cx="14.1" cy="14.1" r="2.75" fill="#0f172a" />
      </svg>

      {showText && (
        <div className="leading-tight">
          <div className="text-xs font-bold tracking-tight text-slate-900 uppercase font-mono">
            AXIS // DECISION
          </div>
          <div className="text-[10px] text-slate-500 font-sans tracking-wide">
            Industrial Prognostics
          </div>
        </div>
      )}
    </div>
  );
}
