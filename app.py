"""Optional Streamlit research dashboard (offline saved test results)."""
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart EV-EMS",layout="wide")
st.title("Smart EV-EMS")
st.caption("2019 New Delhi research simulation • recorded test outputs, not a live charging station")
p=Path(__file__).parent/"results"/"reproduced"
if not (p/"dispatch_metrics.csv").exists():
    st.error("Run python -m src.run first to generate experiment results.")
    st.stop()
m=pd.read_csv(p/"dispatch_metrics.csv",index_col="policy")
policy=st.sidebar.radio("Dispatch policy",["PPO","Rule-based"])
r=m.loc[policy]
c1,c2,c3,c4=st.columns(4)
c1.metric("Total cost",f"₹{r.total_cost_inr:,.0f}")
c2.metric("Demand served",f"{r.ev_satisfaction_pct:.2f}%")
c3.metric("Grid import",f"{r.grid_energy_kwh:,.0f} kWh")
c4.metric("Equivalent cycles",f"{r.equivalent_cycles:.2f}")
st.subheader("Held-out dispatch")
t=pd.read_csv(p/("ppo_dispatch.csv" if policy=="PPO" else "baseline_dispatch.csv"),
              parse_dates=["timestamp"]).set_index("timestamp")
days=st.slider("Hours to display",24,len(t),168,24)
st.line_chart(t.iloc[:days][["solar_kw","grid_kw","battery_discharge_kw","battery_charge_kw","demand_kw"]])
st.line_chart(t.iloc[:days][["soc"]])
st.subheader("Policy comparison")
st.dataframe(m.T)
st.subheader("Forecast evaluation")
st.dataframe(pd.read_csv(p/"forecast_metrics.csv"))
st.caption("Historical project claims are kept separately in results/reported_metrics.csv; these charts show the reconstructed run.")
