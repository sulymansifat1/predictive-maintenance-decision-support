# STEP 7.1 — Maintenance Action Semantics & Comparability Audit

## Evaluated Action Semantics
1. **`Maintain Now` ($H=0$)**: Immediate planned intervention. Machine is taken offline for $T_{PM}=1.0\,\text{h}$ under controlled conditions. Immediate failure risk is reset.
2. **`Maintain Later` ($H \in \{10, 20, 30, 45, 60\}\,\text{min}$)**: Planned intervention scheduled at future horizon $H$. If machine survives until $H$ (prob $1-p_f$), planned PM is executed. If failure occurs before $H$ (prob $p_f$), unplanned corrective repair is executed.
3. **`Continue Operation` ($H=60\,\text{min}$)**: Machine continues in service without scheduling PM. If failure occurs within horizon (prob $p_f$), unplanned corrective cost is paid; if no failure, zero maintenance cost is incurred in this horizon.

## Comparability Audit
All candidate actions are evaluated over the identical operational decision grid under the same background inspection cost ($C_{INSP}$). No action receives an unearned structural advantage.
