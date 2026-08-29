"use client";

import React, { useState, useEffect } from "react";

export default function IntroLoader({ onComplete }: { onComplete?: () => void }) {
  const [progress, setProgress] = useState(0);
  const [phaseText, setPhaseText] = useState("INITIALIZING PROGNOSTICS ARCHITECTURE");
  const [isFadingOut, setIsFadingOut] = useState(false);

  useEffect(() => {
    // Disable body scrolling while loader is active
    document.body.style.overflow = "hidden";

    const totalSteps = 100;
    const duration = 2000; // 2.0s smooth full experience
    const intervalTime = duration / totalSteps;

    let current = 0;
    const timer = setInterval(() => {
      current += 1;
      setProgress(current);

      if (current < 25) {
        setPhaseText("INITIALIZING PROGNOSTICS ARCHITECTURE");
      } else if (current < 55) {
        setPhaseText("LOADING PRONOSTIA DATASET TELEMETRY (n=11)");
      } else if (current < 80) {
        setPhaseText("CALIBRATING 2-LAYER LSTM REGRESSOR");
      } else {
        setPhaseText("MOUNTING RISK-AWARE DECISION ENGINE");
      }

      if (current >= 100) {
        clearInterval(timer);
        setTimeout(() => {
          setIsFadingOut(true);
          setTimeout(() => {
            document.body.style.overflow = "";
            if (onComplete) onComplete();
          }, 450);
        }, 250);
      }
    }, intervalTime);

    return () => {
      clearInterval(timer);
      document.body.style.overflow = "";
    };
  }, [onComplete]);

  return (
    <div
      className={`fixed inset-0 w-screen h-screen z-[99999] bg-[#f8fafc] flex flex-col items-center justify-center transition-opacity duration-500 select-none ${
        isFadingOut ? "opacity-0 pointer-events-none" : "opacity-100 pointer-events-auto"
      }`}
      style={{ margin: 0, padding: 0, top: 0, left: 0, right: 0, bottom: 0 }}
    >
      <div className="w-full max-w-md px-6 flex flex-col items-center text-center space-y-6">
        {/* Animated Precision Bearing Assembly */}
        <div className="relative w-32 h-32 flex items-center justify-center">
          {/* Outer Raceway Spinning */}
          <svg
            className="w-32 h-32 animate-spin"
            style={{ animationDuration: "7s" }}
            viewBox="0 0 100 100"
            fill="none"
          >
            <circle cx="50" cy="50" r="46" stroke="#cbd5e1" strokeWidth="2" strokeDasharray="6 4" />
            <circle
              cx="50"
              cy="50"
              r="40"
              stroke="#2563eb"
              strokeWidth="3"
              strokeDasharray="40 90"
              strokeLinecap="round"
            />
            <circle cx="50" cy="50" r="32" stroke="#e2e8f0" strokeWidth="1.5" />
          </svg>

          {/* Reverse Spinning Bearing Cage with 8 Chrome Balls */}
          <svg
            className="absolute w-32 h-32 animate-spin"
            style={{ animationDuration: "4s", animationDirection: "reverse" }}
            viewBox="0 0 100 100"
            fill="none"
          >
            {/* Inner Ring */}
            <circle cx="50" cy="50" r="22" stroke="#0f172a" strokeWidth="2.5" />
            <circle cx="50" cy="50" r="10" fill="#0f172a" />
            
            {/* 8 Rolling Balls */}
            <circle cx="50" cy="18" r="5" fill="#2563eb" />
            <circle cx="72.6" cy="27.4" r="5" fill="#0f172a" />
            <circle cx="82" cy="50" r="5" fill="#2563eb" />
            <circle cx="72.6" cy="72.6" r="5" fill="#0f172a" />
            <circle cx="50" cy="82" r="5" fill="#2563eb" />
            <circle cx="27.4" cy="72.6" r="5" fill="#0f172a" />
            <circle cx="18" cy="50" r="5" fill="#2563eb" />
            <circle cx="27.4" cy="27.4" r="5" fill="#0f172a" />
          </svg>

          {/* Central Pulse Dot */}
          <div className="absolute w-2.5 h-2.5 rounded-full bg-blue-600 animate-ping opacity-75" />
        </div>

        {/* Project Branding & Title */}
        <div className="space-y-1.5">
          <div className="text-[11px] font-bold tracking-widest text-blue-600 uppercase font-mono">
            AXIS // DECISION SUPPORT
          </div>
          <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight text-slate-900 font-sans">
            Predictive Maintenance
          </h1>
          <p className="text-xs text-slate-500 font-sans">
            Rolling Element Bearing Prognostics &amp; Cost Optimization
          </p>
        </div>

        {/* Progress Bar & Percentage Counter (0 - 100%) */}
        <div className="w-full space-y-2.5 pt-2">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-[10px] text-slate-500 font-semibold tracking-wider uppercase">
              {phaseText}
            </span>
            <span className="text-base font-bold text-slate-900 font-mono tabular-nums">
              {progress}%
            </span>
          </div>

          {/* Full Width Progress Track */}
          <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden p-0.5">
            <div
              className="h-full bg-blue-600 rounded-full transition-all duration-75 ease-out shadow-sm"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>

        {/* Technical Subtext Metadata */}
        <div className="text-[10px] text-slate-400 font-mono flex items-center justify-center gap-2 tracking-wider">
          <span>PRONOSTIA COHORT (n=11)</span>
          <span>•</span>
          <span>QUARANTINE VERIFIED</span>
        </div>
      </div>
    </div>
  );
}
