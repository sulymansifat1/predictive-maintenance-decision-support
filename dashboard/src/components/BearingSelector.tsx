"use client";

import React from "react";
import { getAvailableBearingIds } from "@/lib/dataLoader";

interface BearingSelectorProps {
  selectedBearing: string;
  onSelectBearing: (id: string) => void;
}

export default function BearingSelector({
  selectedBearing,
  onSelectBearing,
}: BearingSelectorProps) {
  const bearingIds = getAvailableBearingIds();

  return (
    <div className="flex items-center gap-2 bg-white p-1 rounded border border-slate-200 shadow-subtle">
      <span className="px-2 text-xs text-slate-700 font-mono font-medium">
        Bearing:
      </span>
      <select
        value={selectedBearing}
        onChange={(e) => onSelectBearing(e.target.value)}
        className="bg-slate-50 text-slate-900 text-xs font-mono font-medium py-1 px-2.5 rounded border border-slate-300 focus:outline-none focus:border-blue-500 cursor-pointer"
      >
        {bearingIds.map((id) => (
          <option key={id} value={id}>
            {id} ({id.startsWith("Bearing1") ? "1800 rpm, 4000 N" : id.startsWith("Bearing2") ? "1650 rpm, 4200 N" : "1500 rpm, 5000 N"})
          </option>
        ))}
      </select>
    </div>
  );
}
