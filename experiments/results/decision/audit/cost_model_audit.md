# STEP 7.1 — Cost Model Equations & Double-Counting Audit

## 1. Parameters & Economic Mechanisms

| Parameter | Unit | Economic Mechanism | Trigger Condition |
| :--- | :---: | :--- | :--- |
| $C_{PM}$ | $\$$ | Planned parts & standard replacement labor | Planned maintenance intervention |
| $C_{CM}$ | $\$$ | Emergency parts & expedited repair labor | Unplanned catastrophic failure |
| $C_{DT}$ | $\$/\text{hour}$ | Lost operational throughput rate | Incurred during machine downtime |
| $C_{PL}$ | $\$$ | Scrap material in progress / collateral damage | Catastrophic bearing seizure only |
| $C_{INSP}$ | $\$$ | Vibration monitoring & sensor maintenance | Continuous fixed background cost |
| $T_{PM}$ | $\text{hours}$ | Scheduled maintenance downtime duration | Planned maintenance intervention |
| $T_{CM}$ | $\text{hours}$ | Emergency corrective downtime duration | Unplanned catastrophic failure |

---

## 2. Implemented Equations

### A. Maintain Now ($H = 0$)
$$\mathbb{E}[C(\text{Now})] = C_{PM} + (C_{DT} \cdot T_{PM}) + C_{INSP}$$
- **Total Planned Cost**: $C_{PM} + C_{DT} \cdot T_{PM}$ ($\$2,000$ in Baseline).
- **Failure Risk Assumption**: Immediate intervention resets degradation state; immediate failure probability in step 0 is negligible.

### B. Maintain Later ($H > 0$)
With failure probability $p_f = P(RUL \le H)$:
$$\mathbb{E}[C(\text{Later}(H))] = (1 - p_f)\left[C_{PM} + C_{DT} \cdot T_{PM}\right] + p_f\left[C_{CM} + C_{DT} \cdot T_{CM} + C_{PL}\right] + C_{INSP}$$

### C. Continue Operation ($H = H_{\max}$)
$$\mathbb{E}[C(\text{Continue})] = p_f\left[C_{CM} + C_{DT} \cdot T_{CM} + C_{PL}\right] + C_{INSP}$$

---

## 3. Double-Counting Audit
- **Check 1**: Is downtime loss counted twice in $C_{DT}$ and $C_{PL}$?
  - **Finding**: NO. $C_{DT} \cdot T_{CM}$ represents the machine downtime rate (idle capacity cost over 5 hours), whereas $C_{PL}$ represents lost WIP scrap/tooling damage resulting specifically from catastrophic seizure.
- **Check 2**: Is inspection cost $C_{INSP}$ added consistently across all options?
  - **Finding**: YES. $C_{INSP}$ is an additive constant that preserves relative cost differentials.

## 4. Verdict
**PASS**: Cost model equations are mathematically consistent, economically distinct, and free of double-counting.