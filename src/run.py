import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from .data import load_data, ROOT, TRAIN_END, TEST_START
from .forecast import fit_forecasters
from .environment import run_policy, summarize, baseline_action
from .ppo import PPO

def plot_results(metrics, baseline, ppo, history, d, forecasts, out):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(2,1,figsize=(12,6),sharex=True)
    for a,target,color,title in [(ax[0],"solar_output_kw","#d28a17","Solar generation"),
                                 (ax[1],"ev_demand_kw","#237c85","EV charging demand")]:
        s=d.loc[TEST_START:TEST_START+pd.Timedelta(days=7),target]
        pred=forecasts[f"{target}_h1"].copy()
        pred.index+=pd.Timedelta(hours=1)
        a.plot(s.index,s,label="Actual",color="#34495e")
        a.plot(s.index,pred.reindex(s.index),label="1h forecast",color=color,alpha=.85)
        a.set_ylabel("kW"); a.set_title(title,loc="left"); a.legend()
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/"forecast_comparison.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(12,8),sharex=True)
    for a,series,title in [(ax[0],"grid_kw","Grid import (kW)"),(ax[1],"soc","Battery state of charge"),(ax[2],"unmet_kw","Unmet EV load (kW)")]:
        for trace,name,c in [(baseline,"Rule based","#536c87"),(ppo,"PPO","#d28a17")]:
            z=trace.iloc[:168]
            a.plot(z.index,z[series],label=name,color=c)
        a.set_ylabel(title); a.legend(loc="upper right")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/"dispatch_comparison.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(figsize=(9,4))
    ax.plot(history.environment_steps,history.training_reward,alpha=.35,label="Episode reward")
    ax.plot(history.environment_steps,history.training_reward.rolling(10,min_periods=1).mean(),label="10-episode mean")
    ax.set(xlabel="Environment steps",ylabel="Reward",title="PPO training (random 7-day episodes)")
    ax.legend(); fig.tight_layout(); fig.savefig(out/"ppo_training.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(1,3,figsize=(11,3.8))
    for a,k,label in zip(ax,["total_cost_inr","ev_satisfaction_pct","grid_energy_kwh"],["Total cost (INR)","EV demand served (%)","Grid import (kWh)"]):
        vals=metrics.loc[["Rule-based","PPO"],k]
        a.bar(["Rule-based","PPO"],vals,color=["#536c87","#d28a17"])
        a.set_title(label); a.bar_label(a.containers[0],fmt="%.1f",fontsize=8); a.set_ylim(0,max(vals)*1.18+1)
    fig.tight_layout(); fig.savefig(out/"kpi_comparison.png",dpi=150); plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--solar-backend",choices=["auto","xgboost","sklearn"],default="auto")
    p.add_argument("--out",type=Path,default=ROOT/"results"/"reproduced")
    args=p.parse_args()
    if args.episodes<1: p.error("--episodes must be at least 1")
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    d=load_data()
    forecasts, scores, models=fit_forecasters(d,args.seed,args.solar_backend)
    scores.to_csv(out/"forecast_metrics.csv",index=False)
    forecasts.to_csv(out/"forecasts.csv")
    frame=d.join(forecasts,how="inner")
    train=frame.loc[frame.index<TRAIN_END]
    val=frame.loc[(frame.index>=TRAIN_END)&(frame.index<TEST_START)]
    test=frame.loc[frame.index>=TEST_START]
    agent=PPO(args.seed)
    history=agent.train(train,val,episodes=args.episodes)
    history.to_csv(out/"training_history.csv",index=False)
    agent.save(out/"ppo_actor.npz")
    base=run_policy(test,baseline_action)
    rl=run_policy(test,lambda env:agent.action(env.observation()))
    base.to_csv(out/"baseline_dispatch.csv"); rl.to_csv(out/"ppo_dispatch.csv")
    metrics=pd.DataFrame({"Rule-based":summarize(base),"PPO":summarize(rl)}).T
    metrics.index.name="policy"; metrics.to_csv(out/"dispatch_metrics.csv")
    manifest=dict(seed=args.seed,episodes=args.episodes,train_hours=len(train),validation_hours=len(val),
        test_hours=len(test),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        sklearn=sklearn.__version__,solar_model=models[("solar_output_kw",1)][0],
        model_type="NumPy PPO",data="India_Dataset_Overview.xlsx raw worksheet (CSV export)",
        test_start=str(TEST_START))
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    plot_results(metrics,base,rl,history,d,forecasts,out)
    print(scores.to_string(index=False)); print(metrics.T.to_string())
if __name__=="__main__":
    main()
