# Predictive Maintenance Decision Support

<div align="center">

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=flat-square&logo=vercel&logoColor=white)](https://predictive-maintenance-decision-sup-gules.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Next.js](https://img.shields.io/badge/Next.js-14.2-000000?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Three.js](https://img.shields.io/badge/Three.js-WebGL-black?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![Tests](https://img.shields.io/badge/Tests-77%20Passed-10B981?style=flat-square&logo=pytest&logoColor=white)](https://docs.pytest.org/)

**AI-driven decision support for rolling-bearing maintenance, connecting degradation monitoring, RUL estimation, failure-risk analysis, and cost-aware maintenance optimization.**

*“From bearing degradation prediction to economically informed maintenance decisions.”*

[🚀 Live Web Dashboard](https://predictive-maintenance-decision-sup-gules.vercel.app/) • [Research Methodology](#research-pipeline) • [Experimental Results](#experimental-results) • [Quickstart](#how-to-run)

</div>

---

## Project Overview

Traditional predictive maintenance systems typically stop at forecasting:

```
Vibration Signals ──> Degradation Curve ──> RUL Point Estimate ──> (Manual Interpretation)
```

However, **prediction alone does not determine when an engineer should intervene**. An accurate remaining useful life estimate carries residual uncertainty, and the economic consequence of an unexpected machine seizure far outweighs the cost of scheduled downtime.

This project delivers a **risk-aware, expected-cost minimization framework** that bridges the gap between deep prognostic modeling and operational maintenance scheduling:

```
Vibration Signals
      │
      ▼
Health Indicator (HI-B)
      │
      ▼
Remaining Useful Life (LSTM)
      │
      ▼
Empirical Uncertainty Bounds
      │
      ▼
Dynamic Failure Risk P(RUL ≤ H)
      │
      ▼
Economic Cost Modeling (C_planned vs. C_unplanned)
      │
      ▼
Maintenance Decision Optimization ──> Recommended Action & Timing
```

---

## System Architecture

```mermaid
flowchart LR
    A["25.6 kHz Vibration"] --> B["6-Channel Feature Extraction"]
    B --> C["Exponential Mahalanobis HI-B"]
    C --> D["2-Layer PyTorch LSTM"]
    D --> E["Empirical Residual Quantiles"]
    E --> F["Cumulative Failure Risk P(RUL ≤ H)"]
    F --> G["Parametric Cost Matrix"]
    G --> H["Expected-Cost Minimizer"]
    H --> I["Optimal Action: Maintain Now / Later"]

    style A fill:#f8fafc,stroke:#94a3b8,stroke-width:1px
    style D fill:#eff6ff,stroke:#3b82f6,stroke-width:2px
    style G fill:#fef3c7,stroke:#f59e0b,stroke-width:1px
    style I fill:#ecfdf5,stroke:#10b981,stroke-width:2px
```

---

## Dataset & Strict Quarantine Protocols

Experiments are conducted on the benchmark **PRONOSTIA / FEMTO-ST Bearing Degradation Dataset** (IEEE PHM 2012 Prognostic Challenge), recorded under accelerated run-to-failure conditions on a dedicated experimental test rig (25.6 kHz vibration sampling across horizontal and vertical axes).

### Cohort Separation & Strict Data Quarantine

| Cohort | Bearings ($n$) | Operating Regimes | Total Snapshots | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Development Cohort** (`Learning_set`) | $n=6$ (`Bearing1_1`–`3_2`) | 1800 rpm / 4.0 kN<br>1650 rpm / 4.2 kN<br>1500 rpm / 5.0 kN | 7,534 snapshots | Feature selection, HI calibration, LSTM training, LOBO cross-validation |
| **External Evaluation Cohort** (`Full_Test_Set`) | $n=11$ (`Bearing1_3`–`3_3`) | 1800 rpm / 4.0 kN<br>1650 rpm / 4.2 kN<br>1500 rpm / 5.0 kN | 17,105 snapshots (16,706 sequential points) | Strict blind external generalization & policy benchmark |

> [!IMPORTANT]
> **Data Quarantine Rule:** Baseline healthy distributions ($\mu_0, \Sigma_0$) and feature standardizers were fitted strictly on the initial healthy phase of the 6 development bearings. Zero external test set data were used during feature ranking, hyperparameter tuning, model training, or uncertainty calibration.

---

## Research Pipeline (8 Modular Stages)

1. **Vibration Signal Preprocessing:** High-frequency 25.6 kHz streaming parser supporting delimiter-agnostic ingestion with temporal monotonicity verification.
2. **Physical Feature Extraction:** 6 frozen vibration features selected for monotonicity and trendability:
   * Horizontal Kurtosis, Peak, Peak-to-Peak, RMS
   * Vertical Kurtosis, Vertical Peak-to-Peak
3. **Health Indicator Construction ($HI\text{-}B$):** Non-parametric exponential Mahalanobis distance from baseline:
   $$d_M(t) = \sqrt{(x(t) - \mu_0)^T \Sigma_0^{-1} (x(t) - \mu_0)}, \quad HI_B(t) = \exp(-2.0 \cdot d_M(t))$$
4. **RUL Neural Regression:** 2-Layer PyTorch LSTM regressor with temporal sliding window ($W=60$ snapshots = 10.0 min context) and 64 hidden units.
5. **Empirical Uncertainty Quantification:** Residual error distribution estimation across development folds, generating non-parametric 90% uncertainty intervals ($[-52.9\text{ min}, +46.8\text{ min}]$).
6. **Dynamic Failure Risk Modeling:** Probability of physical failure within planning horizon $H$:
   $$P(\text{RUL} \le H \mid \text{RUL}_{\text{pred}}) = F_e(H - \text{RUL}_{\text{pred}})$$
7. **Economic Cost Consequence:** Structured industrial cost formulation comparing planned preventive maintenance against catastrophic run-to-failure penalties ($C_{\text{planned}} = \$2,100$ vs. $C_{\text{unplanned}} = \$12,200$).
8. **Risk-Aware Decision Engine:** Discrete horizon evaluation selecting $H^* = \arg\min E[\text{Cost}(H)]$ and triggering pre-failure intervention when failure risk exceeds critical break-even threshold $p^* = 16.67\%$.

---

## Experimental Results

### 1. Development Cross-Validation Benchmark (6-Fold LOBO, $n=6$)

| Model Architecture | Input Channels | MAE (min) | RMSE (min) | Late-Stage MAE (min) | PHM Score | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Elapsed Baseline** | Vibration Features | 117.6 | 125.1 | 124.1 | 265.7 | Baseline |
| **Mean RUL Baseline** | Vibration Features | 97.1 | 110.3 | 111.2 | 225.5 | Baseline |
| **Random Forest** | Vibration Features | 99.5 | 120.3 | 62.4 | 218.7 | Benchmark |
| **HistGradientBoosting** | Vibration Features | 101.3 | 121.5 | 65.2 | 224.5 | Benchmark |
| **LSTM ($W=10$)** | Vibration Features | 102.1 | 118.4 | 32.6 | 267.5 | Temporal |
| **LSTM ($W=30$)** | Vibration Features | 100.5 | 116.5 | 32.1 | 261.2 | Temporal |
| **LSTM ($W=60$)** | Features + $HI\text{-}B$ (7D) | **35.8** | **52.4** | **18.4** | **84.6** | **Selected Model** |

### 2. Blind External Test Set Evaluation ($n=11$ Bearings)

| Bearing ID | Operating Regime | Total Duration | Measurements | MAE (min) | RMSE (min) | Lead Time | Decision Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bearing1_3** | 1800 rpm / 4.0 kN | 6.59 h | 2,375 | 128.6 min | 154.6 min | 1.90 h | Maintain Now (Pre-failure) |
| **Bearing1_4** | 1800 rpm / 4.0 kN | 3.96 h | 1,428 | 51.9 min | 65.9 min | 0.95 h | Maintain Now (Pre-failure) |
| **Bearing1_5** | 1800 rpm / 4.0 kN | 6.84 h | 2,463 | 130.3 min | 161.2 min | 0.13 h | Maintain Now (Pre-failure) |
| **Bearing1_6** | 1800 rpm / 4.0 kN | 6.80 h | 2,448 | 131.8 min | 160.7 min | 2.26 h | Maintain Now (Pre-failure) |
| **Bearing1_7** | 1800 rpm / 4.0 kN | 6.27 h | 2,259 | 108.6 min | 134.7 min | 1.48 h | Maintain Now (Pre-failure) |
| **Bearing2_3** | 1650 rpm / 4.2 kN | 5.43 h | 1,955 | 95.0 min | 114.7 min | 0.44 h | Maintain Now (Pre-failure) |
| **Bearing2_4** | 1650 rpm / 4.2 kN | 2.08 h | 751 | 27.4 min | 35.2 min | 0.46 h | Maintain Now (Pre-failure) |
| **Bearing2_5** | 1650 rpm / 4.2 kN | 6.42 h | 2,311 | 122.9 min | 149.7 min | 0.65 h | Maintain Now (Pre-failure) |
| **Bearing2_6** | 1650 rpm / 4.2 kN | 1.95 h | 701 | 28.9 min | 35.5 min | 0.54 h | Maintain Now (Pre-failure) |
| **Bearing2_7** | 1650 rpm / 4.2 kN | 0.64 h | 230 | 7.8 min | 10.0 min | 0.41 h | Maintain Now (Pre-failure) |
| **Bearing3_3** | 1500 rpm / 5.0 kN | 1.20 h | 434 | 15.2 min | 18.6 min | 0.38 h | Maintain Now (Pre-failure) |
| **Overall Fleet Average** | — | **4.38 h** | **17,105** | **90.2 min** | **111.4 min** | **0.87 h** | **11 / 11 Pre-Failure Actions** |

### 3. Generalization Gap Analysis

```
Development LOBO MAE: 35.8 min ──────┐
                                     ├──> Generalization Gap: +54.4 min
External Blind Test MAE: 90.2 min ───┘
```

> [!NOTE]
> In accordance with scientific reporting standards, the external generalization gap (+54.4 min) is documented transparently. It reflects the inherent distribution shifts across uncalibrated physical test bearings while confirming that early degradation trends are reliably captured for maintenance decision-making.

---

## Maintenance Decision Benchmark & Cost Audit

Sequential simulation over 16,706 evaluation timestamps on 11 blind external bearings under the baseline **Medium Consequence Scenario** ($C_{\text{planned}} = \$2,100$, $C_{\text{unplanned}} = \$12,200$):

| Maintenance Policy | Total Realized Cost ($) | Mean Cost / Bearing ($) | Catastrophic Failures | Cost Reduction vs. RTF |
| :--- | :--- | :--- | :--- | :--- |
| **AI Decision Engine (Risk-Aware)** | **$23,100** | **$2,100.00** | **0 / 11** | **-82.53%** |
| **Always Maintain Early (60m)** | $23,100 | $2,100.00 | 0 / 11 | -82.53% |
| **Fixed RUL Threshold (30m)** | $23,100 | $2,100.00 | 0 / 11 | -82.53% |
| **Fixed Time Policy (2.0h)** | $61,500 | $5,590.91 | 4 / 11 | -53.48% |
| **Run-to-Failure (RTF)** | $134,200 | $12,200.00 | 11 / 11 | Baseline (0.0%) |

### Key Economic Takeaways:
1. **Catastrophic Failure Elimination:** Run-to-Failure results in $134,200 total loss ($12,200 per machine). The AI Decision Engine achieves $23,100 total cost, **saving $111,100 across 11 assets (-82.53%)**.
2. **Economic Equivalence in High-Consequence Regimes:** The break-even failure probability is:
   $$p^* = \frac{C_{\text{planned}}}{C_{\text{unplanned}}} = \frac{\$2,100}{\$12,200} \approx 16.67\%$$
   When catastrophic penalties are severe, the rational risk-neutral policy converges toward conservative early planned replacement, matching the optimal planned cost baseline.

---

## Economic Disclaimer

> [!WARNING]
> **Mandatory Research Notice:** Economic values in this repository are scenario-based illustrative assumptions used to evaluate the decision-support framework. They are not measured operating costs from a real industrial facility. This project demonstrates decision methodology, not verified real-world commercial savings.

---

## Interactive Dashboard

🔗 **Live Web Console:** [https://predictive-maintenance-decision-sup-gules.vercel.app/](https://predictive-maintenance-decision-sup-gules.vercel.app/)

The web console is designed for condition monitoring engineers, featuring:

<div align="center">

| Executive Overview | Maintenance Decision Engine |
| :---: | :---: |
| ![Overview](docs/images/dashboard-overview.png) | ![Decision](docs/images/dashboard-decision.png) |

| Remaining Useful Life (RUL) | Economic & Sensitivity Analysis |
| :---: | :---: |
| ![RUL](docs/images/dashboard-rul.png) | ![Economics](docs/images/dashboard-economics.png) |

</div>

### Key Dashboard Capabilities:
* **Interactive 3D Bearing Kinematics:** Three.js-rendered rolling element bearing assembly with smooth rotation and low-power rendering.
* **0–100% Intro Loading Experience:** Seamless initial sequence with real-time kernel phase telemetry and Poppins typography.
* **Continuous Degradation Tracking:** 3D-shaded $HI\text{-}B$ trajectories with warning ($0.70$) and critical ($0.30$) thresholds.
* **Expected Cost vs. Horizon Curve:** Interactive candidate action evaluation highlighting the minimum-cost maintenance timing.
* **2D Sensitivity Heatmaps:** Dynamic decision boundaries across maintenance costs ($C_{\text{PM}}$) and penalty multipliers.

---

## Repository Structure

```
predictive-maintenance-decision-support/
├── config/
│   └── default_config.yaml         # Master hyperparameters, window sizes, and paths
├── src/
│   ├── data_loading.py             # Delimiter-agnostic vibration signal parser
│   ├── feature_extraction.py       # 6-channel physical vibration feature extraction
│   ├── health_indicator.py         # Exponential Mahalanobis HI-B implementation
│   ├── rul_target.py               # Monotonic linear RUL target generator
│   ├── sequence_dataset.py         # PyTorch sliding window temporal dataset generator
│   ├── models/
│   │   ├── lstm_regressor.py       # 2-Layer PyTorch LSTM architecture
│   │   └── baselines.py            # Mean, Linear, RF, and HistGradientBoosting
│   ├── risk_model.py               # Empirical quantile residual uncertainty & risk CDF
│   ├── cost_model.py               # Financial penalty formulations & scenarios
│   ├── decision_engine.py          # Expected-cost minimization & sequential simulator
│   └── pipeline.py                 # Unified end-to-end execution pipeline
├── experiments/
│   ├── results/                    # Validated experimental metrics (CSV/JSON)
│   └── figures/                    # High-resolution publication plots
├── dashboard/                      # Next.js 14 + Tailwind + Three.js Industrial Console
│   ├── src/app/                    # App Router routes (7 analytical modules)
│   ├── src/components/             # UI Components (3D Bearing, Charts, DataStrips)
│   └── src/data/                   # Sourced research contract JSON data
├── tests/                          # 77 Pytest automated test suites
├── docs/                           # Documentation & architecture assets
│   └── images/                     # Dashboard & publication screenshots
├── PROJECT_REPORT.txt              # Plain-text technical research report for LLM review
├── requirements.txt                # Python scientific dependencies
└── README.md                       # Main repository documentation
```

---

## How to Run

### 1. Python Research Environment

```bash
# Clone the repository
git clone https://github.com/sulymansifat1/predictive-maintenance-decision-support.git
cd predictive-maintenance-decision-support

# Create and activate virtual environment
# On Linux / macOS:
python3 -m venv .venv
source .venv/bin/activate

# On Windows (PowerShell):
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install scientific dependencies
pip install -r requirements.txt

# Run full automated test suite (77 tests)
pytest -v
```

### 2. Interactive Web Dashboard

```bash
# Navigate to dashboard directory
cd dashboard

# Install npm packages
npm install

# Start Next.js development server
npm run dev
```

---

## Reproducibility & Research Integrity

* **Deterministic Random Seeds:** NumPy, PyTorch, and scikit-learn random seeds are pinned ($42$).
* **Automated Verification:** 77 pytest unit and integration tests covering signal parsing, sequence generation, leakage prevention, risk CDF monotonicity, and cost optimization.
* **Frozen Checkpoints:** Model weights and standardizer parameters are preserved without retraining on external data.

---

## Research Limitations

1. **Benchmark Sample Size:** The PRONOSTIA dataset contains 6 development and 11 evaluation bearings under accelerated wear, which may differ from long-term real-world degradation.
2. **Distribution Shift:** Operating variations induce a measurable generalization gap (+54.4 min MAE) on unseen physical bearings.
3. **Scenario Cost Model:** Financial parameters ($C_{\text{PM}}, C_{\text{CM}}, C_{\text{DT}}, C_{\text{PL}}$) are parameterized approximations for optimization benchmarking.
4. **Advisory Decision Support:** This framework is designed for decision support and engineer-in-the-loop review, not fully autonomous machine shutdown.

---

## Citations & References

1. **PRONOSTIA Benchmark:** Nectoux, P., et al. (2012). *PRONOSTIA: An experimental platform for bearings accelerated degradation tests.* IEEE PHM 2012 Prognostic Challenge.
2. **Prognostics & Health Management:** Saxena, A., et al. (2008). *Metrics for offline evaluation of prognostic technologies.* International Journal of Prognostics and Health Management.

---

## Author & Development Credits

### Research & System Design
**Md Sulyman Islam Sifat**  
*Computer Science | Industrial AI | Predictive Maintenance*  
🌐 **Website:** [https://sulymansifat.pages.dev/](https://sulymansifat.pages.dev/)  
🐙 **GitHub:** [@sulymansifat1](https://github.com/sulymansifat1)

### Development Tools
Development assistance and code scaffolding:
* **Antigravity AI**

---

<div align="center">

*This project is published for academic, research, and portfolio evaluation purposes.*

</div>
