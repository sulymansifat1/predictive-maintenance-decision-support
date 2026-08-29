import bearingsSummaryData from "@/data/bearings_summary.json";
import policyBenchmarksData from "@/data/policy_benchmarks.json";
import sensitivityData from "@/data/sensitivity_data.json";
import modelEvaluationData from "@/data/model_evaluation.json";
import methodologyData from "@/data/methodology_metadata.json";

import type {
  BearingDetail,
  BearingSummaryItem,
  PolicyScenarioResult,
  CostScenarioDefinition,
  BreakEvenItem,
  SensitivityGridItem,
  ModelSummaryItem,
  GeneralizationGapItem,
  PipelineStage,
} from "./types";

// Static imports for per-bearing JSON files for instant synchronous loading
import b1_3 from "@/data/bearings/Bearing1_3.json";
import b1_4 from "@/data/bearings/Bearing1_4.json";
import b1_5 from "@/data/bearings/Bearing1_5.json";
import b1_6 from "@/data/bearings/Bearing1_6.json";
import b1_7 from "@/data/bearings/Bearing1_7.json";
import b2_3 from "@/data/bearings/Bearing2_3.json";
import b2_4 from "@/data/bearings/Bearing2_4.json";
import b2_5 from "@/data/bearings/Bearing2_5.json";
import b2_6 from "@/data/bearings/Bearing2_6.json";
import b2_7 from "@/data/bearings/Bearing2_7.json";
import b3_3 from "@/data/bearings/Bearing3_3.json";

const BEARING_MAP: Record<string, BearingDetail> = {
  Bearing1_3: b1_3 as unknown as BearingDetail,
  Bearing1_4: b1_4 as unknown as BearingDetail,
  Bearing1_5: b1_5 as unknown as BearingDetail,
  Bearing1_6: b1_6 as unknown as BearingDetail,
  Bearing1_7: b1_7 as unknown as BearingDetail,
  Bearing2_3: b2_3 as unknown as BearingDetail,
  Bearing2_4: b2_4 as unknown as BearingDetail,
  Bearing2_5: b2_5 as unknown as BearingDetail,
  Bearing2_6: b2_6 as unknown as BearingDetail,
  Bearing2_7: b2_7 as unknown as BearingDetail,
  Bearing3_3: b3_3 as unknown as BearingDetail,
};

export function getAllBearingsSummary(): BearingSummaryItem[] {
  return bearingsSummaryData as unknown as BearingSummaryItem[];
}

export function getBearingDetail(bearingId: string): BearingDetail | null {
  return BEARING_MAP[bearingId] || null;
}

export function getAvailableBearingIds(): string[] {
  return Object.keys(BEARING_MAP);
}

export function getPolicyBenchmarks(): {
  scenarios_comparison: PolicyScenarioResult[];
  ai_vs_always_early_per_bearing: any[];
  cost_scenarios_definition: Record<string, CostScenarioDefinition>;
} {
  return policyBenchmarksData as any;
}

export function getSensitivityData(): {
  breakeven_curve: BreakEvenItem[];
  sensitivity_grid: SensitivityGridItem[];
  boundary_sweep: any[];
} {
  return sensitivityData as any;
}

export function getModelEvaluationData(): {
  models_summary: ModelSummaryItem[];
  generalization_gap: GeneralizationGapItem[];
  frozen_architecture: Record<string, any>;
} {
  return modelEvaluationData as any;
}

export function getMethodologyMetadata(): {
  project_title: string;
  pipeline_stages: PipelineStage[];
  dataset_info: Record<string, string>;
  claim_guardrails: string[];
} {
  return methodologyData as any;
}
