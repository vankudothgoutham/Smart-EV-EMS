# Resume and placement interview preparation

## Resume entry

**Smart EV-EMS | Machine Learning & Reinforcement Learning | Academic research project**

Use only bullets that reflect your actual contribution and your verified run:
- Developed a forecast-assisted EV charging station energy-management research
  prototype using tree-based solar prediction, Random Forest demand prediction,
  and continuous-action PPO dispatch for 100 kW PV and 200 kWh battery storage.
- Evaluated on 8,760 hourly 2019 New Delhi records with chronological train,
  validation and test splits; measured 1-hour-ahead solar R² of 0.973 and EV
  demand R² of 0.938 in the reconstructed CPU experiment.
- Built a constraint-aware simulator and reproducible benchmarking pipeline
  comparing grid energy, battery throughput, cost, and EV service; the held-out
  PPO reconstruction met 100% demand, with costs 0.25% above the greedy baseline.

If you present the historical academic result instead, qualify it: "Compared
PPO and rule-based dispatch; historical simulation reported 44.1% lower
operating cost alongside a reduction in demand served from 100% to 59.84%."
Do not describe it as equivalent-service savings, deployed performance, or
99.96% classification accuracy.

## 60-second interview introduction

The project investigates energy management for an EV charging station with
solar PV, battery storage and a grid connection. We forecast solar generation
and charging demand and feed those predictions into a reinforcement-learning
controller. The controller chooses continuous battery charging or discharging
power while the simulator enforces SOC, capacity and power limits. We evaluate
electricity costs, battery cycling, dependence on the grid and EV service.
A chronological evaluation on the India dataset showed strong one-hour-ahead
forecasting. Our original benchmark exhibited a cost-service trade-off;
the rebuilt service-preserving experiment serves all demand but does not
outperform the greedy controller on total cost. That motivates better reward
design, tariff-aware benchmarks and constraint optimization.

## Questions you should prepare

1. **Why ML plus RL?** Forecasting estimates future supply/demand; RL decides
   actions given uncertainty, tariffs, storage and present conditions.
2. **Why a time split?** Random splits can leak temporal patterns across train and
   test. Use earlier data for learning and later data for evaluation.
3. **What is PPO?** An on-policy actor-critic algorithm that optimizes a clipped
   policy ratio objective. The actor proposes actions; critic estimates returns.
4. **What does the action mean?** Positive means battery discharge into EV load,
   negative means charging from surplus solar and available grid capacity.
5. **What does SOC mean?** Stored battery energy divided by 200 kWh.
6. **Why is battery efficiency included?** Charging and discharging lose energy;
   equal one-way efficiencies are sqrt(0.92) in this simulation.
7. **Why did the original cost fall so much?** Only 59.84% of demand was served.
   Reduced service and grid purchases are intertwined; fair cost comparison
   requires matching delivered energy and terminal battery SOC.
8. **What are R², MAE and RMSE?** R² measures fit relative to the mean predictor;
   MAE is average absolute forecast error; RMSE emphasizes large errors.
9. **What is the difference between forecasting and optimization?** Forecasts
   describe predicted values; policy actions control the system.
10. **Why is XGBoost optional here?** The original research names XGBoost.
    The reconstruction supports it; its verified runtime used scikit-learn's
    histogram gradient boosting due to available dependencies.
11. **How is battery degradation measured?** Throughput penalty per kWh of charge
    plus discharge; equivalent full cycles = throughput / (2 × capacity).
12. **What is the novelty?** Combining dual forecasts, continuous dispatch,
    battery degradation and India-specific data in a research prototype.
    Do not claim the combination is globally novel without a literature search.
13. **How would you improve it?** Hard service/deadline constraints, validated
    tariffs, forecast uncertainty, tariff-aware baselines, multiple seeds,
    additional years and realistic battery aging.
14. **What did you personally do?** Explain only your actual contributions, and
    acknowledge teammates, academic materials and the reconstructed code.
