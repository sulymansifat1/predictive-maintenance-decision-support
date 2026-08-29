"use client";

import React, { useState } from "react";
import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";
import IntroLoader from "@/components/IntroLoader";

export default function DashboardShell({ children }: { children: React.ReactNode }) {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [introActive, setIntroActive] = useState(true);

  return (
    <>
      {introActive && (
        <IntroLoader onComplete={() => setIntroActive(false)} />
      )}
      <div
        className={`flex min-h-screen bg-[#f8fafc] text-slate-900 antialiased font-sans transition-opacity duration-700 ${
          introActive ? "opacity-0 pointer-events-none" : "opacity-100"
        }`}
      >
        <Sidebar isOpen={mobileNavOpen} onClose={() => setMobileNavOpen(false)} />
        <div className="flex-1 flex flex-col min-w-0">
          <Header onOpenMobileNav={() => setMobileNavOpen(true)} />
          <main className="flex-1 p-4 md:p-6 lg:p-8 max-w-7xl w-full mx-auto space-y-6">
            {children}
          </main>
        </div>
      </div>
    </>
  );
}
