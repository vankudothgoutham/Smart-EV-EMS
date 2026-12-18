"""One-hour energy dispatch; battery sign is positive for discharge."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Config:
    pv_kw: float = 100.
    capacity_kwh: float = 200.
    battery_kw: float = 50.
    grid_kw: float = 150.
    min_soc: float = .10
    max_soc: float = .95
    initial_soc: float = .50
    roundtrip_eff: float = .92
    degradation_inr_per_kwh: float = 2.
    unmet_inr_per_kwh: float = 100.
    peak_penalty: float = .01
    dt: float = 1.

class DispatchEnv:
    """Solar-priority controller with one continuous battery command in [-1,1].
    Grid serves residual demand; import-only simulation (no export revenue).
    """
    def __init__(self, frame, config=Config()):
        self.frame = frame.copy()
        self.c = config
        self.reset()

    def reset(self):
        self.i = 0
        self.energy = self.c.initial_soc*self.c.capacity_kwh
        return self.observation()

    def observation(self):
        if self.i >= len(self.frame):
            return np.zeros(12, dtype=float)
        r = self.frame.iloc[self.i]
        h = self.frame.index[self.i].hour
        p = self.frame.index[self.i].dayofweek
        return np.array([r.solar_output_kw/100, r.ev_demand_kw/150, self.energy/self.c.capacity_kwh,
            r.grid_price_inr_per_kwh/12, np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
            np.sin(2*np.pi*p/7), np.cos(2*np.pi*p/7),
            r.solar_output_kw_h1/100, r.ev_demand_kw_h1/150,
            r.solar_output_kw_h24/100, r.ev_demand_kw_h24/150])

    def step(self, action):
        c = self.c
        row = self.frame.iloc[self.i]
        solar = min(c.pv_kw, row.solar_output_kw)
        demand = row.ev_demand_kw
        e0 = self.energy
        eta = np.sqrt(c.roundtrip_eff)
        direct = min(solar, demand)
        surplus, residual = solar-direct, demand-direct
        charge = discharge = 0.
        request = np.clip(float(action), -1., 1.)*c.battery_kw
        if request >= 0:
            discharge = max(0., min(request, residual, (e0-c.min_soc*c.capacity_kwh)*eta/c.dt))
        else:
            max_charge = max(0., (c.max_soc*c.capacity_kwh-e0)/(eta*c.dt))
            charge = min(-request,max_charge,surplus+max(0.,c.grid_kw-residual))
        solar_charge = min(surplus,charge)
        grid_charge = charge-solar_charge
        grid_for_ev = min(max(0., c.grid_kw-grid_charge), max(0.,residual-discharge))
        grid = grid_for_ev+grid_charge
        served = direct+discharge+grid_for_ev
        unmet = max(0., demand-served)
        if unmet < 1e-9:
            unmet = 0.
            served = demand
        curtailed = surplus-solar_charge
        self.energy = e0 + eta*charge*c.dt - discharge*c.dt/eta
        cost_grid = grid*c.dt*row.grid_price_inr_per_kwh
        cost_wear = c.degradation_inr_per_kwh*(charge+discharge)*c.dt
        cost = cost_grid+cost_wear
        # Cost is normalized to tame reward scale; unmet demand is heavily penalized.
        reward = -(cost+c.unmet_inr_per_kwh*unmet*c.dt+c.peak_penalty*grid**2)/1000.
        done = self.i == len(self.frame)-1
        # Penalize ending below initial SOC (discourage a free terminal discharge).
        if done:
            reward -= max(0., c.initial_soc*c.capacity_kwh-self.energy)*8./1000.
        record = dict(timestamp=self.frame.index[self.i], solar_kw=solar, demand_kw=demand,
            served_kw=served, unmet_kw=unmet, solar_used_kw=direct+solar_charge,
            solar_curtailed_kw=curtailed, battery_charge_kw=charge,battery_discharge_kw=discharge,
            grid_kw=grid, soc=self.energy/c.capacity_kwh, grid_cost_inr=cost_grid,
            degradation_cost_inr=cost_wear, total_cost_inr=cost, reward=reward)
        self.i += 1
        return self.observation(), reward, done, record

def baseline_action(env):
    r = env.frame.iloc[env.i]
    # Greedy baseline: charge only from solar surplus, otherwise discharge to meet deficit.
    return float(np.clip((r.ev_demand_kw-r.solar_output_kw)/env.c.battery_kw,-1,1))

def run_policy(frame, policy, config=Config()):
    env = DispatchEnv(frame, config)
    records = []
    while env.i < len(frame):
        _, _, _, rec = env.step(policy(env))
        records.append(rec)
    return pd.DataFrame(records).set_index("timestamp")

def summarize(trace, config=Config()):
    dt = config.dt
    demand = trace.demand_kw.sum()*dt
    served = trace.served_kw.sum()*dt
    grid = trace.grid_kw.sum()*dt
    throughput = (trace.battery_charge_kw+trace.battery_discharge_kw).sum()*dt
    return dict(hours=len(trace), demand_kwh=demand, served_kwh=served,
        ev_satisfaction_pct=100*served/demand if demand else float("nan"),
        grid_energy_kwh=grid, grid_dependency_pct=100*grid/demand if demand else float("nan"),
        grid_peak_kw=trace.grid_kw.max(), solar_used_kwh=trace.solar_used_kw.sum()*dt,
        solar_curtailed_kwh=trace.solar_curtailed_kw.sum()*dt,
        grid_cost_inr=trace.grid_cost_inr.sum(), degradation_cost_inr=trace.degradation_cost_inr.sum(),
        total_cost_inr=trace.total_cost_inr.sum(),
        cost_per_served_kwh=trace.total_cost_inr.sum()/served if served else float("nan"),
        equivalent_cycles=throughput/(2*config.capacity_kwh),
        initial_soc=config.initial_soc, final_soc=trace.soc.iloc[-1],
        min_soc=trace.soc.min(), max_soc=trace.soc.max())
