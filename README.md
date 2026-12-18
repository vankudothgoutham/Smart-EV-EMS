# Smart EV-EMS
### Forecast-assisted energy management for solar-powered EV charging stations

**Research prototype | IIIT Allahabad, Department of ECE | India case study, 2019**

A reproducible Python research implementation of hourly energy management for an EV
charging station equipped with a 100 kW photovoltaic array, a 200 kWh battery and
a 150 kW grid connection. It combines tree-based solar and EV-load forecasting
with continuous-action Proximal Policy Optimization (PPO) and evaluates the
result against a rule-based dispatch policy.

> **Research integrity:** This repository is a reconstruction from the supplied academic
> report, presentation and India workbook, not the original project source code.
> Historical claims are separated from newly generated results. The reported
> 44.1% cost reduction came with only 59.84% EV demand served; it is not an
> equivalent-service saving. In the included reconstructed run, PPO served 100%
> of demand but cost 0.25% more than the greedy baseline. See the [research note](docs/research_report.md).

## Problem statement

Solar generation, EV arrivals and electricity tariffs change throughout the day.
A controller must decide how much battery power to charge or discharge while
meeting charging demand, limiting grid imports, keeping the battery within
safe state-of-charge bounds, and accounting for energy and battery wear costs.

## Architecture

```mermaid
flowchart TD
    A[Hourly India dataset] --> B[Time-series features and chronological splits]
    B --> C[Solar forecast: XGBoost or histogram gradient boosting]
    B --> D[EV demand forecast: Random Forest]
    C --> E[Dispatch environment]
    D --> E
    E --> F[PPO actor: continuous battery action]
    F --> E
    E --> G[Energy balance, SOC, costs and reward]
    G --> H[PPO critic and clipped policy update]
    H --> F
    G --> I[Held-out evaluation and plots]
    I --> J[Streamlit offline dashboard]
```

- **Stage 1:** Direct 1-hour and 24-hour-ahead predictions using observations
  available at the forecast issue time and future calendar features.
- **Stage 2:** PPO actor-critic learns a continuous battery command in [-1, 1].
  The physics layer prioritizes direct solar, constrains battery charge/discharge
  and uses the grid for remaining demand. A large unmet-load penalty protects service.
- **Evaluation:** Same 1,308 test hours, battery capacity, initial SOC and demand
  for greedy rule-based and PPO dispatch. The validation split selects the PPO
  snapshot; the test split is not used for selection.

## Dataset and validation split

The supplied workbook has 8,760 uninterrupted hourly records from January to
December 2019. Data provenance is documented in [data/README.md](data/README.md).

| Partition | Start | End | Hours |
|---|---|---|---:|
| Warm-up (lag history) | Jan 1 00:00 | Jan 2 23:00 | 48 |
| Train | Jan 3 00:00 | Sep 14 01:00 | 6,098 |
| Validation | Sep 14 02:00 | Nov 7 11:00 | 1,306 |
| Test | Nov 7 12:00 | Dec 31 23:00 | 1,308 |

The original normalized 49-column splits are retained for provenance, not used
for training. Models learn from raw kW data with explicitly causal features.
The original tariff header named USD even though the workbook's Indian values
are in INR/kWh; the raw CSV fixes that header. Five numerical tariff levels are
present (₹5.50, ₹6.50, ₹8.00, ₹9.50 and ₹11.20), despite the report's four-tier wording.

## Reconstructed results (seed 42)

A CPU run with 150 PPO training episodes (25,200 environment steps) and the
scikit-learn solar fallback produced these test results. R² is a regression
goodness-of-fit statistic, not classification accuracy.

| Forecast | Horizon | R² | MAE (kW) | RMSE (kW) |
|---|---:|---:|---:|---:|
| Solar – histogram gradient boosting | 1 h | 0.9735 | 1.380 | 2.640 |
| EV – Random Forest | 1 h | 0.9382 | 7.325 | 9.033 |
| Solar – histogram gradient boosting | 24 h | 0.8469 | 2.730 | 6.338 |
| EV – Random Forest | 24 h | 0.9408 | 7.198 | 8.835 |

The 24-hour solar forecast underperformed persistence on the test data; all
other learned forecasts beat persistence on RMSE. A single-seed run does not
establish statistical superiority.

![Forecast comparison](results/reproduced/forecast_comparison.png)

| India test metric | Rule-based | PPO |
|---|---:|---:|
| Total operational cost (INR) | 446,584.89 | 447,688.42 |
| Served EV demand | 100.00% | 100.00% |
| Grid energy (kWh) | 53,496.98 | 53,640.51 |
| Equivalent battery cycles | 1.003 | 1.751 |
| Cost per served kWh (INR) | 6.627 | 6.644 |

![Dispatch results](results/reproduced/dispatch_comparison.png)

![KPI comparison](results/reproduced/kpi_comparison.png)

## Historical academic benchmark (as reported, not reproduced)

| India test metric | Rule-based | Reported PPO |
|---|---:|---:|
| Total operational cost (INR) | 446,602.66 | 249,578.15 |
| Grid energy purchased (kWh) | 53,496.6 | 32,799.4 |
| EV demand served | **100.00%** | **59.84%** |

The nominal 44.1% cost reduction must be interpreted alongside the 40.16-point
service loss. Lower demand served accounts for a material portion of the reduced
energy expenditure. Reported US results are preserved in the historical CSV
but cannot be reproduced without the Boulder raw dataset. No hardware
deployment, battery lifetime extension or feeder overload mitigation is proven.

## Quick start (Windows / macOS / Linux)

Open a terminal in this repository (the folder containing this README).
Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell: ` .\.venv\Scripts\Activate.ps1 `  
macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.run --episodes 150 --solar-backend sklearn
```

Quick smoke run: `python -m src.run --episodes 5 --solar-backend sklearn --out results/smoke`

To use XGBoost and the dashboard:

```bash
python -m pip install -r requirements-full.txt
python -m src.run --episodes 150 --solar-backend xgboost --out results/xgboost_run
streamlit run app.py
```

The dashboard reads the saved `results/reproduced` run. To display a different
run, change the path in `app.py` or generate that run into the default directory.
XGBoost and Streamlit are optional; these paths were not executed in the
reconstruction environment. The included PPO is implemented in NumPy rather
than requiring PyTorch, Gymnasium or Stable-Baselines3.

## Repository layout

```text
Smart-EV-EMS/
├── README.md
├── app.py                      # Optional dashboard
├── requirements.txt            # Minimal CPU dependencies
├── requirements-full.txt       # XGBoost and Streamlit
├── CITATION.cff
├── data/
│   ├── india_hourly_2019.csv    # Unscaled model input
│   ├── legacy_*_normalized.csv  # Original normalized splits, archival
│   └── README.md                # Dictionary and provenance
├── src/                        # Forecast, physics, PPO, experiment runner
├── tests/                      # Data, causal features and energy constraints
├── notebooks/                  # Walkthrough notebook
├── results/
│   ├── reported_metrics.csv    # Academic source figures
│   ├── reported_forecast_metrics.csv
│   └── reproduced/             # Executed experiment, traces, metrics, plots
├── docs/                       # Research write-up, resume and GitHub guide
└── .github/workflows/ci.yml
```

## Research extensions

- Add hard service-level constraints (or explicit deferred-load deadlines) and
  compare cost at matched service and final SOC.
- Test a tariff-aware battery controller, stochastic forecasts and forecast ablations.
- Fit and validate across multiple years/regions; report multiple random seeds.
- Verify the exact tariff schedule and EV-load generation/measurement provenance.
- Improve battery aging with temperature, depth-of-discharge and calendar aging.
- Evaluate on hardware only after electrical and operational safety validation.

## Credits and citation

Academic project team: V. Goutham, J. Akshath Adithya, G. Sriram.
Supervisor: Dr. Ashutosh Kumar Singh, IIIT Allahabad (as listed on the presentation).
The project draws on Asha Rani et al. (2024), PPO (Schulman et al., 2017),
XGBoost (Chen & Guestrin, 2016), and the NASA POWER data source described by
the supplied report. See [references](docs/references.md).

No open-source license is assigned here because ownership and dataset redistribution
rights have not been established. Confirm team/institution permission and upstream
data terms before publishing publicly. Original confidential academic documents
are intentionally not bundled in this public-facing reconstruction.
