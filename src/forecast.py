import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .data import features, partition, TARGETS, START

def fit_forecasters(d, seed=42, backend="auto"):
    """Train only on chronological train labels; evaluate by target timestamp."""
    metrics, predictions, models = [], {}, {}
    for h in (1, 24):
        x = features(d, h).loc[START:]
        target_time = x.index + pd.Timedelta(hours=h)
        split = partition(target_time)
        for target in TARGETS:
            y = d[target].shift(-h).reindex(x.index)
            train = (split == "train") & y.notna().to_numpy()
            if target == "solar_output_kw":
                try:
                    if backend == "sklearn":
                        raise ImportError
                    from xgboost import XGBRegressor
                    model = XGBRegressor(n_estimators=180, max_depth=5, learning_rate=.06,
                                         random_state=seed, n_jobs=2, objective="reg:squarederror")
                    name = "XGBoost"
                except ImportError:
                    if backend == "xgboost":
                        raise RuntimeError("Install xgboost to use this backend.")
                    model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
                                                          learning_rate=.06, random_state=seed)
                    name = "HistGradientBoosting (fallback)"
            else:
                model = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=3,
                                               random_state=seed, n_jobs=2)
                name = "RandomForest"
            model.fit(x.loc[train], y.loc[train])
            pred = np.maximum(model.predict(x), 0.)
            if target == "solar_output_kw":
                pred = np.minimum(pred, 100.)
            predictions[f"{target}_h{h}"] = pd.Series(pred, index=x.index)
            models[(target, h)] = (name, model, list(x.columns))
            persistence = d[target].reindex(x.index).to_numpy()
            for group in ("validation", "test"):
                mask = (split == group) & y.notna().to_numpy()
                for method, values in ((name, pred), ("Persistence", persistence)):
                    a, b = y.to_numpy()[mask], values[mask]
                    metrics.append(dict(target=target, horizon_hours=h, split=group, model=method,
                                        n=len(a), mae_kw=mean_absolute_error(a,b),
                                        rmse_kw=np.sqrt(mean_squared_error(a,b)), r2=r2_score(a,b)))
    return pd.DataFrame(predictions), pd.DataFrame(metrics), models
