import unittest
import numpy as np
import pandas as pd
from src.data import load_data, features, TRAIN_END, TEST_START
from src.environment import Config, DispatchEnv, run_policy, baseline_action, summarize
from src.ppo import PPO

def sample():
    return pd.DataFrame({
        "solar_output_kw":[80.,0.,10.],"ev_demand_kw":[20.,70.,30.],
        "grid_price_inr_per_kwh":[5.5,11.2,8.],
        "solar_output_kw_h1":[0.,10.,0.],"ev_demand_kw_h1":[70.,30.,20.],
        "solar_output_kw_h24":[80.,0.,10.],"ev_demand_kw_h24":[20.,70.,30.]
    },index=pd.date_range("2019-01-01",periods=3,freq="h"))

class TestEMS(unittest.TestCase):
    def test_data(self):
        d=load_data()
        self.assertEqual(len(d),8760)
        self.assertEqual(len(d.loc[d.index>=TEST_START]),1308)
        self.assertEqual(len(d.loc[(d.index>=TRAIN_END)&(d.index<TEST_START)]),1306)
        self.assertEqual(set(d.grid_price_inr_per_kwh.unique()),{5.5,6.5,8.,9.5,11.2})

    def test_no_future_features(self):
        d=load_data()
        before=features(d,24)
        cutoff=d.index[500]
        d.loc[d.index>cutoff,"ev_demand_kw"]=9999
        d.loc[d.index>cutoff,"solar_output_kw"]=9999
        pd.testing.assert_frame_equal(before.loc[:cutoff],features(d,24).loc[:cutoff])

    def test_energy_balance(self):
        t=run_policy(sample(),baseline_action)
        np.testing.assert_allclose(t.solar_kw+t.grid_kw+t.battery_discharge_kw,
                                   t.served_kw+t.battery_charge_kw+t.solar_curtailed_kw)
        np.testing.assert_allclose(t.demand_kw,t.served_kw+t.unmet_kw)
        self.assertTrue((t.soc>=.1-1e-8).all() and (t.soc<=.95+1e-8).all())
        self.assertTrue((t.grid_kw<=150).all())
        self.assertTrue(((t.battery_charge_kw*t.battery_discharge_kw)==0).all())
        self.assertAlmostEqual(summarize(t)["ev_satisfaction_pct"],100)

    def test_soc_transition(self):
        e=DispatchEnv(sample())
        old=e.energy
        _,_,_,r=e.step(-1)
        self.assertAlmostEqual(e.energy,old+np.sqrt(.92)*r["battery_charge_kw"])
        old=e.energy
        ## Discharging must account for efficiency.
        _,_,_,r=e.step(1)
        self.assertAlmostEqual(e.energy,old-r["battery_discharge_kw"]/np.sqrt(.92))

    def test_grid_limit_and_unmet(self):
        frame=sample()
        frame.iloc[0,frame.columns.get_loc("ev_demand_kw")]=300.
        frame.iloc[0,frame.columns.get_loc("solar_output_kw")]=0.
        e=DispatchEnv(frame)
        _,_,_,r=e.step(-1)
        self.assertEqual(r["grid_kw"],150.)
        self.assertEqual(r["unmet_kw"],150.)
        self.assertEqual(r["battery_charge_kw"],0.)

    def test_actor_bounds_and_update(self):
        frame=pd.concat([sample()]*4,ignore_index=True)
        frame.index=pd.date_range("2019-01-01",periods=len(frame),freq="h")
        p=PPO(seed=7)
        old=[w.copy() for w in p.actor.params]
        hist=p.train(frame,frame,episodes=1,length=6)
        self.assertEqual(len(hist),1)
        self.assertTrue(any(not np.array_equal(x,y) for x,y in zip(old,p.actor.params)))
        self.assertLessEqual(abs(p.action(DispatchEnv(frame).observation())),1.)

if __name__=="__main__":
    unittest.main()
