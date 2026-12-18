# Smart EV-EMS: Forecast-Assisted Energy Management for Solar-Powered EV Charging Stations

**Research reproduction and critical evaluation**  
Academic team: V. Goutham, J. Akshath Adithya, G. Sriram  
Department of Electronics and Communication Engineering, IIIT Allahabad  
Supervisor (academic project): Dr. Ashutosh Kumar Singh

## Abstract

A solar-assisted charging station must coordinate a variable renewable resource,
battery storage and grid purchases while delivering EV charging service. This
research prototype reconstructs a two-stage forecasting and continuous-action
reinforcement learning architecture from the supplied academic presentation,
report and hourly New Delhi dataset. A chronological 2019 analysis uses
6,098 training, 1,306 validation and 1,308 test hours after a 48-hour feature
warm-up. In the verified CPU run, one-hour-ahead solar histogram gradient
boosting achieved test R² = 0.9735 and Random Forest EV-load prediction achieved
R² = 0.9382. A NumPy PPO agent was evaluated in a physics-constrained simulator
with 100 kW PV, 200 kWh storage and 150 kW grid import. Both reconstructed
policies fulfilled 100% of test demand, but PPO's total cost was 0.25% higher
than a greedy baseline. Historical academic results claimed 44.1% cost
reduction with 59.84% EV service; the reduction is not comparable at equal
service. The study highlights the need for explicit service and terminal-energy
constraints, fair baselines, and transparent data provenance.

**Keywords:** EV charging; microgrid; forecasting; PPO; battery degradation;
time-of-use tariff; reproducibility.

## 1. Motivation and research questions

1. Can causal short-horizon predictions improve solar and EV demand accuracy
   relative to persistence?
2. Can a continuous battery policy reduce grid costs without compromising EV
   energy delivery or physical constraints?
3. How sensitive are conclusions to service metrics, battery throughput and
   terminal state of charge?

The academic work uses the 2024 Asha Rani et al. paper as its starting point.
The supplied documents propose adding dual predictive models, a solar and
battery microgrid, multi-objective dispatch and battery wear. This repository
does not replicate the base-paper TQC implementation; it reconstructs the
proposed architecture. The exact novelty relative to the literature needs
independent verification.

## 2. Data and experimental protocol

The source is the workbook's unscaled 8,760-hour raw table for New Delhi 2019.
The accompanying report attributes meteorology to NASA POWER and EV demand to
Indian fleet profiles. The underlying acquisition/generation scripts were not
supplied. The data have no missing values or duplicate timestamps, and contain
five price levels in INR/kWh. The archived normalized splits have 49 columns
and do not provide a fitted scaler, so the reconstruction derives features
directly from raw observations.

Issue-time features: observed environmental variables, solar output, EV load
and arrivals, lags of 1, 2, 3, 6, 12, 24 and 48 hours, rolling means/standard
deviations, cyclic target-time calendar features. Target is the raw kW value
at t+1 or t+24. Current observations at time t are allowed, but no future
weather/target values are used. The model is trained on targets before
Sep 14 02:00 and tested on targets from Nov 7 12:00 onward. Validation selects
the PPO checkpoint. Train-set forecasts are in-sample during RL training;
validation and test models are frozen. Weather reanalysis and fleet profile
uncertainty remain limitations.

## 3. Methods

### 3.1 Forecast models

Stage 1 uses gradient-boosted regression for solar power (XGBoost supported;
verified run uses scikit-learn HistGradientBoosting) and random forest for EV
demand. Direct models are trained separately for forecast horizons of 1 hour
and 24 hours. Persistence uses the last observed value as the benchmark.

MAE = mean(|y - ŷ|); RMSE = sqrt(mean((y - ŷ)^2)); R² = 1 - SSE/SST.
These statistics quantify predictive quality, not classification accuracy.

### 3.2 Physical energy model

At each hourly step, direct solar supplies charging demand first. Battery
discharge serves any remaining demand; charge can use surplus solar and spare
grid capacity. The grid supplies residual EV demand within its limit. Surplus
solar is curtailed; there is no export revenue in this reconstruction.

Power balance:
`P_solar + P_grid + P_discharge = P_served + P_charge + P_curtailed`
and `P_demand = P_served + P_unmet`.

Stored energy evolves as
`E[t+1] = E[t] + eta_c P_charge dt - P_discharge dt / eta_d`.
Here dt=1 hour, eta_c=eta_d=sqrt(0.92), and SOC=E/200.
SOC limits are [0.10, 0.95], charging/discharging limit is 50 kW, initial SOC
is 0.50, PV limit 100 kW, grid import limit 150 kW. Charging and discharging
are mutually exclusive. Equivalent cycles are total charge/discharge
throughput divided by twice nominal battery capacity.

Cost = sum(grid power × tariff × dt + 2 INR/kWh × throughput × dt).
Reward additionally penalizes unmet EV energy at 100 INR/kWh and quadratic
grid import at 0.01 per kW², then normalizes by 1,000. A terminal penalty
discourages ending below the initial SOC; it is not a hard terminal constraint.

### 3.3 PPO control

A 12-dimensional observation contains scaled current solar, demand, SOC,
price, cyclic hour/day and predicted solar/demand at 1h and 24h horizons.
The continuous action a=tanh(z) controls signed battery power; z is sampled
from a Gaussian whose mean is produced by a two-layer 32-unit tanh actor.
A separate critic estimates discounted return. Fixed exploration standard
deviation = 0.55. The PPO objective uses
`L = E[min(r A, clip(r, 1-epsilon, 1+epsilon) A)]`,
where r is the ratio of current and behavior-policy action densities,
A is generalized advantage estimation, epsilon=0.2, gamma=0.99, lambda=0.95.
The implementation uses Adam, actor LR=3e-4, critic LR=1e-3, 8 update epochs,
168-hour random training episodes, 150 episodes and seed 42. Validation
selects a deterministic actor checkpoint based on cost and service.
This is a compact NumPy implementation, not the original Gymnasium/PPO code.

## 4. Results: verified reconstructed experiment

| Model / horizon | Test MAE (kW) | Test RMSE (kW) | Test R² | Persistence RMSE |
|---|---:|---:|---:|---:|
| Solar / 1h | 1.380 | 2.640 | 0.9735 | 6.130 |
| EV / 1h | 7.325 | 9.033 | 0.9382 | 22.753 |
| Solar / 24h | 2.730 | 6.338 | 0.8469 | 5.497 |
| EV / 24h | 7.198 | 8.835 | 0.9408 | 16.304 |

24h solar underperforms persistence on test RMSE. There is no basis to infer
operational 24-hour accuracy from R² alone.

| Test KPI (1,308 hours) | Greedy | PPO |
|---|---:|---:|
| EV load served (kWh) | 67,385.28 | 67,385.28 |
| Demand served (%) | 100.00 | 100.00 |
| Grid energy (kWh) | 53,496.98 | 53,640.51 |
| Grid peak (kW) | 124.25 | 124.25 |
| Total cost incl. wear (INR) | 446,584.89 | 447,688.42 |
| Cost per served kWh (INR) | 6.627 | 6.644 |
| Equivalent battery cycles | 1.003 | 1.751 |
| Final SOC (%) | 10 | 10 |

PPO costs approximately 1,103.53 INR more (+0.247%) at equivalent energy service
and equal terminal SOC. This negative result does not invalidate the forecasting
stage; it motivates stronger action/reward design, additional baselines and
multiple seeds. Both policies draw stored energy down to the minimum SOC.

## 5. Historical result reconciliation

The supplied academic report (p. 7) claims India cost of 446,602.66 INR versus
249,578.15 INR, a 44.1% reduction, grid energy falling from 53,496.6 to
32,799.4 kWh, and service falling from 100% to 59.84%. Using total test demand
of 67,385.28 kWh, the historical served demand is approximately 40,323 kWh.
The operational cost per served kWh is approximately 6.63 INR baseline versus
6.19 INR PPO, only about 6.6% lower, and still not necessarily a fair matched-load
comparison because the times served may differ. No claim of equivalent-service
44.1% savings is justified.

The report also claims 32.4% lower US cost with service declining from 99.45%
to 61.58%. The US raw data are unavailable. The written report and slides differ
on Indian cycle counts (1.00/0.10 versus 1.03/0.12); preserve those distinctions.
Historical claims of eight-year battery life, feeder peak relief and actual
real-time deployment are not established by the supplied simulation summaries.

## 6. Limitations and future work

- Single year, single seed, no original training code, scaler or checkpoints.
- Forecast target definition, EV-data provenance, timezone and tariff validity
  need independent verification. XGBoost option and dashboard not runtime-tested.
- Standard TQC is generally continuous-action; verify the base paper's actual
  configuration instead of relying on the deck's discrete-TQC characterization.
- Throughput cost is a simplified battery-aging surrogate. No measured battery
  longevity, hardware validation or causal impact on transformer overload.
- Replace unconstrained soft service loss with required service level or explicit
  deferrable loads and deadlines; use a terminal SOC constraint and tariff-aware
  baseline; perform multi-seed sensitivity and forecast-ablation studies.

## 7. Conclusion

A runnable research prototype and a transparent test protocol have been
provided. Strong short-term forecasts alone do not guarantee superior control.
These experiments show why comparing policies requires equal service and
physical constraints, not just a lower cost total. The included code and
artifacts enable reproducible follow-up studies.

References: see [references.md](references.md).
