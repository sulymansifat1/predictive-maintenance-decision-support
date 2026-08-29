# CLAIM GUARDRAILS — Scientific Boundaries & Academic Integrity

**Document Status**: LOCKED & MANDATORY  
**Project**: AI-Driven Predictive Maintenance Decision Support for Rolling Bearings  
**Execution Phase**: STEP 8 — Final Research Integration & Evaluation  
**Date**: August 2026  

---

## 1. Purpose of Claim Guardrails

This document establishes explicit boundaries separating scientifically defensible assertions from unsupported overclaims for the research thesis, technical reports, and SOPs.

---

## 2. Classification Matrix of Research Claims

| Topic | Scientifically Defensible & Valid Claims | Invalid, Misleading, or Prohibited Claims |
| :--- | :--- | :--- |
| **System Maturity** | "An **AI-driven predictive maintenance decision-support prototype** for rolling bearings." | "A deployment-ready, commercial, autonomous plant controller." |
| **Economic Analysis** | "A **risk-aware expected-cost optimization framework** evaluated across illustrative operational cost scenarios." | "Proven empirical factory savings of 82.6% in a real manufacturing plant." |
| **Failure Prevention** | "The risk-hedging policy successfully triggered preventive maintenance before physical seizure across the evaluated test cohort under high failure penalty assumptions." | "Guaranteed 100% elimination of all mechanical failures on any bearing." |
| **RUL Modeling** | "Evaluated generalization on unseen run-to-failure bearing trajectories from the PRONOSTIA testbed." | "Universal RUL prediction accuracy applicable to all turbomachinery without site calibration." |
| **Decision Nature** | "Decision **support** recommendations designed to assist reliability engineers by presenting quantified failure probabilities and expected cost trade-offs." | "Autonomous, automated maintenance execution replacing human reliability engineering oversight." |
| **Sample Size & Statistics** | "Demonstrated proof-of-concept performance across 6 development and 11 external laboratory test bearings." | "Asymptotically proven statistical universality and industrial validation across global manufacturing fleets." |

---

## 3. Mandatory Contextual Disclaimers

Every scientific presentation of this research MUST include the following three disclosures:

1. **Dataset Origin**: All vibration data is sourced from the PRONOSTIA / FEMTO accelerated degradation test rig (NASA PCoE repository), characterized by rapid laboratory run-to-failure dynamics (1 to 8 hours), which differ from multi-year industrial bearing fatigue lives.
2. **Cost Model Assumptions**: The PRONOSTIA dataset contains zero financial or labor records. All cost figures ($C_{PM}, C_{CM}, C_{DT}, C_{PL}$) represent parameterized economic scenarios derived from engineering maintenance literature, not empirical accounting ledger entries.
3. **Risk-Averse Early Interventions**: Under severe failure penalty structures ($C_{CM} + C_{DT} T_{CM} + C_{PL} \gg C_{PM}$), the decision engine rationally chooses early preventive replacement in the presence of early-life RUL uncertainty. This reflects economic risk hedging rather than pinpoint temporal accuracy.
