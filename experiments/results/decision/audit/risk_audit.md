# STEP 7.1 — Failure-Risk Formulation & Monotonicity Audit

## 1. Risk Formulation
For candidate maintenance horizon $H$ and prediction $\widehat{RUL}$:
$$P(RUL \le H) = P(\widehat{RUL} - e \le H) = P(e \ge \widehat{RUL} - H)$$

Using the empirical training error distribution $\{e_j\}_{j=1}^M$:
$$P(RUL \le H) = \frac{1}{M} \sum_{j=1}^M \mathbb{I}\left(e_j \ge \widehat{RUL} - H\right)$$

## 2. Monotonicity Proofs & Audits
1. **Monotonicity with Respect to Predicted RUL ($\\widehat{RUL}$)**:
   - As $\widehat{RUL}$ decreases (bearing approaches end of life), the threshold $\theta = \widehat{RUL} - H$ strictly decreases.
   - Since $e$ distribution is fixed, the number of residuals $e_j \ge \theta$ is non-decreasing.
   - Therefore, $\frac{\partial P(RUL \le H)}{\partial \widehat{RUL}} \le 0$ (Failure risk never decreases as predicted RUL decreases).

2. **Monotonicity with Respect to Maintenance Horizon ($H$)**:
   - As $H$ increases (deferring maintenance further into the future), the threshold $\theta = \widehat{RUL} - H$ strictly decreases.
   - Therefore, $\frac{\partial P(RUL \le H)}{\partial H} \ge 0$ (Failure risk never decreases as maintenance horizon increases).

3. **Boundary Conditions**:
   - For $H \to 0$ (immediate): $\theta = \widehat{RUL}$, so $P(RUL \le 0)$ represents the probability that the bearing is already at or past failure.
   - For $H \to \infty$: $\theta \to -\infty$, so $P(RUL \le \infty) = 1.0$.

## 3. Verdict
**PASS**: The empirical failure-risk model obeys all fundamental probability axioms and monotonicity constraints.