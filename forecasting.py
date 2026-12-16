"""Forecasting engine for the Toronto Island ferry ticket demand dashboard.

Direct multi-horizon forecasting: for every horizon h (in 15-minute steps) a separate
model predicts the count at time t+h from features known at time t.
"""
import io

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:  # xgboost is an optional extension
    HAS_XGB = False

STEP = pd.Timedelta("15min")
HORIZONS = {"15 min": 1, "30 min": 2, "1 hour": 4, "2 hours": 8}  # label -> steps
BASELINES = ["Naive", "Moving Average"]
MODELS = BASELINES + ["Linear Regression", "Random Forest", "Gradient Boosting"] + (
    ["XGBoost"] if HAS_XGB else []
)
GAP_OPTIONS = [
    "Interpolate gaps up to 1 hour (mask longer gaps)",
    "Mask all gaps",
    "Zero-fill all gaps",
]
QS = [0.025, 0.10, 0.90, 0.975]


# --------------------------------------------------------------------------- data
def load_raw(data: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data))
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.drop_duplicates("Timestamp").sort_values("Timestamp").set_index("Timestamp")
    return df[["Sales Count", "Redemption Count"]]


def regularize(df: pd.DataFrame, col: str, years: int, gap: str) -> pd.Series:
    """Strict 15-minute grid for the last `years` years, with the chosen gap policy."""
    start = df.index.max() - pd.DateOffset(years=years)
    s = df.loc[df.index >= start, col].astype(float).asfreq("15min")
    if gap == GAP_OPTIONS[0]:
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        short = isna & (run_len <= 4)
        s = s.where(~short, s.interpolate(limit_area="inside"))
    elif gap == GAP_OPTIONS[2]:
        s = s.fillna(0.0)
    return s


def build_features(s: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame(index=s.index)
    X["lag_0"] = s
    for lag in (1, 2, 4, 8):
        X[f"lag_{lag}"] = s.shift(lag)
    for w in (4, 8, 16):
        r = s.rolling(w, min_periods=w)
        X[f"roll_mean_{w}"] = r.mean()
        X[f"roll_std_{w}"] = r.std()
        X[f"roll_max_{w}"] = r.max()
    idx = s.index
    X["hour"] = idx.hour + idx.minute / 60
    X["dow"] = idx.dayofweek
    X["month"] = idx.month
    X["weekend"] = (idx.dayofweek >= 5).astype(int)
    return X


# --------------------------------------------------------------------------- models
def make_model(name):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=120, max_depth=14, min_samples_leaf=5, max_samples=0.6,
            n_jobs=-1, random_state=0,
        )
    if name == "Gradient Boosting":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
    if name == "XGBoost" and HAS_XGB:
        return XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.06,
                            subsample=0.8, n_jobs=-1, random_state=0)
    return None  # baselines need no fitting


def predict(name, model, X: pd.DataFrame) -> np.ndarray:
    if name == "Naive":
        return X["lag_0"].to_numpy()
    if name == "Moving Average":
        return X["roll_mean_4"].to_numpy()
    return np.clip(model.predict(X), 0, None)


def _fit_intervals(pred, resid, n_bins=5):
    """Empirical residual quantiles, conditional on the predicted level (bins)."""
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.digitize(pred, edges)
    tab = []
    for k in range(len(edges) + 1):
        r = resid[b == k]
        tab.append(np.quantile(r if len(r) > 30 else resid, QS))
    return edges, np.array(tab)


def _apply_intervals(pred, edges, tab):
    q = tab[np.digitize(pred, edges)]
    return {k: np.clip(pred + q[:, i], 0, None) for i, k in enumerate(["lo95", "lo80", "hi80", "hi95"])}


# --------------------------------------------------------------------------- benchmark
def run_benchmark(s: pd.Series, models, progress=None):
    """Time-based 70/10/20 split: fit on train, calibrate intervals on calib, score on test."""
    X = build_features(s)
    valid = X.dropna().index.intersection(s.dropna().index)
    if len(valid) < 3000:
        raise ValueError("Not enough continuous data in this window - widen the training window or change the gap policy.")
    c1, c2 = valid[int(0.7 * len(valid))], valid[int(0.8 * len(valid))]
    thr = float(s[s.index < c1].dropna().quantile(0.95))
    feats = list(X.columns)
    results, fitted = {}, {}
    total, done = len(models) * len(HORIZONS), 0
    for h in HORIZONS.values():
        d = X.assign(y=s.shift(-h)).dropna()
        tr, ca, te = d[d.index < c1], d[(d.index >= c1) & (d.index < c2)], d[d.index >= c2]
        for name in models:
            m = make_model(name)
            if m is not None:
                m.fit(tr[feats], tr["y"])
            p_ca = predict(name, m, ca[feats])
            edges, tab = _fit_intervals(p_ca, ca["y"].to_numpy() - p_ca)
            p_te = predict(name, m, te[feats])
            res = pd.DataFrame({"origin": te.index, "actual": te["y"].to_numpy(), "pred": p_te},
                               index=te.index + h * STEP)
            for k, v in _apply_intervals(p_te, edges, tab).items():
                res[k] = v
            results[(name, h)] = res
            fitted[(name, h)] = (m, edges, tab)
            done += 1
            if progress:
                progress(done / total, f"{name} - {h * 15} min")
    return {"results": results, "fitted": fitted, "thr": thr, "cuts": (c1, c2), "feats": feats}


def latest_forecast(bench, s: pd.Series, model: str) -> pd.DataFrame:
    """True forward forecast from the most recent fully-featured origin in the data."""
    X = build_features(s).dropna()
    row = X.iloc[[-1]]
    out = []
    for label, h in HORIZONS.items():
        m, edges, tab = bench["fitted"][(model, h)]
        p = predict(model, m, row[bench["feats"]])
        iv = _apply_intervals(p, edges, tab)
        out.append({"horizon": label, "target": row.index[0] + h * STEP, "pred": float(p[0]),
                    **{k: float(v[0]) for k, v in iv.items()}})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- metrics / KPIs
def kpi_table(bench, model: str) -> pd.DataFrame:
    thr, rows = bench["thr"], []
    for label, h in HORIZONS.items():
        r = bench["results"][(model, h)]
        e = r["actual"] - r["pred"]
        big = r["actual"] >= 5
        peaks = r["actual"] >= thr
        rows.append({
            "Horizon": label,
            "MAE": e.abs().mean(),
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAPE (%)": (e.abs()[big] / r["actual"][big]).mean() * 100,
            "Forecast Accuracy (%)": max(0.0, 100 * (1 - e.abs().sum() / max(r["actual"].sum(), 1e-9))),
            "Peak Miss Rate (%)": (r["pred"][peaks] < thr).mean() * 100 if peaks.any() else np.nan,
            "Conf. Band Width (95%)": (r["hi95"] - r["lo95"]).mean(),
            "Coverage 95% (%)": ((r["actual"] >= r["lo95"]) & (r["actual"] <= r["hi95"])).mean() * 100,
        })
    df = pd.DataFrame(rows)
    df["Error Drift (%)"] = (df["MAE"] / df["MAE"].iloc[0] - 1) * 100
    return df


def lead_time(bench, model: str):
    """For each actual spike, the longest horizon at which the model already forecast it."""
    thr = bench["thr"]
    base = bench["results"][(model, 1)]
    spikes = base.index[base["actual"] >= thr]
    if len(spikes) == 0:
        return np.nan, np.nan
    lead = np.zeros(len(spikes))
    for h in HORIZONS.values():
        hit = bench["results"][(model, h)]["pred"].reindex(spikes).to_numpy() >= thr
        lead = np.maximum(lead, np.where(hit, h * 15, 0))
    return float(lead.mean()), float((lead > 0).mean() * 100)
