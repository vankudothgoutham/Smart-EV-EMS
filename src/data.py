from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = pd.Timestamp("2019-09-14 02:00")
TEST_START = pd.Timestamp("2019-11-07 12:00")
START = pd.Timestamp("2019-01-03 00:00")
TARGETS = ["solar_output_kw", "ev_demand_kw"]

def load_data(path=ROOT / "data/india_hourly_2019.csv"):
    d = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    if not d.index.is_unique or not d.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be unique and ordered.")
    if not (d.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected uninterrupted hourly samples.")
    required = TARGETS + ["grid_price_inr_per_kwh", "irradiance_wm2", "cloud_cover",
                          "temperature_c", "humidity", "wind_speed_ms", "num_evs_arrived"]
    if d[required].isna().any().any() or not np.isfinite(d[required].to_numpy()).all():
        raise ValueError("Missing or non-finite required data.")
    if (d[TARGETS + ["grid_price_inr_per_kwh"]] < 0).any().any():
        raise ValueError("Negative load, generation or tariff.")
    return d

def features(d, horizon):
    """Rows are forecast issue times t. Future calendar is known; no future data is used."""
    x = d[["irradiance_wm2", "cloud_cover", "temperature_c", "humidity", "wind_speed_ms",
           "num_evs_arrived", *TARGETS]].copy()
    for col in TARGETS:
        for lag in (1, 2, 3, 6, 12, 24, 48):
            x[f"{col}_lag{lag}"] = d[col].shift(lag)
        for window in (3, 6, 24):
            x[f"{col}_roll{window}"] = d[col].rolling(window).mean()
            x[f"{col}_std{window}"] = d[col].rolling(window).std()
    future = d.index + pd.Timedelta(hours=horizon)
    for name, v, p in (("hour", future.hour, 24), ("dow", future.dayofweek, 7),
                       ("month", future.month-1, 12), ("doy", future.dayofyear-1, 365)):
        x[f"{name}_sin"] = np.sin(2*np.pi*v/p)
        x[f"{name}_cos"] = np.cos(2*np.pi*v/p)
    x["target_weekend"] = (future.dayofweek >= 5).astype(int)
    return x

def partition(target_time):
    return np.where(target_time < TRAIN_END, "train",
                    np.where(target_time < TEST_START, "validation", "test"))
