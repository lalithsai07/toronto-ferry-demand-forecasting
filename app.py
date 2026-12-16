"""Toronto Island Ferry - Short-Term Ticket Demand Forecasting & Decision Support.

Run:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecasting as fc

st.set_page_config(page_title="Ferry Demand Forecasting", page_icon="⛴️", layout="wide")

DEFAULT_CSV = Path(__file__).parent / "Toronto_Island_Ferry_Tickets.csv"
COLORS = {"actual": "#1f2937", "pred": "#2563eb", "band95": "rgba(37,99,235,0.15)",
          "band80": "rgba(37,99,235,0.30)", "peak": "#dc2626"}


# --------------------------------------------------------------------------- cached steps
@st.cache_data(show_spinner="Loading data...")
def get_raw(data: bytes):
    return fc.load_raw(data)


@st.cache_data(show_spinner=False)
def get_series(data_id, col, years, gap, _raw):
    return fc.regularize(_raw, col, years, gap)


@st.cache_resource(show_spinner=False)
def get_bench(data_id, col, years, gap, models, _s):
    bar = st.progress(0.0, text="Training models...")
    try:
        return fc.run_benchmark(_s, list(models), lambda p, t: bar.progress(p, text=f"Training: {t}"))
    finally:
        bar.empty()


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("⛴️ Ferry Demand Forecast")
upload = st.sidebar.file_uploader("Ticket CSV (optional)", type="csv",
                                  help="Defaults to Toronto_Island_Ferry_Tickets.csv next to app.py")
if upload is not None:
    data_bytes, data_id = upload.getvalue(), upload.name + str(upload.size)
elif DEFAULT_CSV.exists():
    data_bytes, data_id = DEFAULT_CSV.read_bytes(), "default"
else:
    st.error("Upload the ferry ticket CSV in the sidebar to begin.")
    st.stop()

raw = get_raw(data_bytes)
target = st.sidebar.radio("Forecast target", ["Sales Count", "Redemption Count"])
max_years = int((raw.index.max() - raw.index.min()).days // 365)
years = st.sidebar.slider("Training window (most recent years)", 1, max(max_years, 2), 3,
                          help="More years = more data but slower training and more COVID-era noise.")
gap = st.sidebar.selectbox("Missing-interval handling", fc.GAP_OPTIONS)
models = st.sidebar.multiselect("Models to train", fc.MODELS, default=fc.MODELS)
if not fc.HAS_XGB:
    st.sidebar.caption("XGBoost not installed - `pip install xgboost` to enable it.")

series = get_series(data_id, target, years, gap, raw)
st.title("Short-Term Ferry Ticket Demand Forecasting")
st.caption("Predictive decision support for Toronto Island ferry operations · 15 min to 2 hour horizons")

tab_eda, tab_fc, tab_cmp, tab_kpi = st.tabs(
    ["📊 Overview", "🔮 Forecast Explorer", "⚖️ Model Comparison", "🎯 KPIs & Uncertainty"])

# --------------------------------------------------------------------------- overview
with tab_eda:
    obs = series.dropna()
    c = st.columns(4)
    c[0].metric("Observed intervals", f"{len(obs):,}")
    c[1].metric("Coverage", f"{obs.index.min():%b %Y} - {obs.index.max():%b %Y}")
    c[2].metric("Mean per 15 min", f"{obs.mean():.1f}")
    c[3].metric("Peak interval", f"{int(obs.max()):,}", f"{obs.idxmax():%d %b %Y %H:%M}", delta_color="off")
    st.caption(f"{series.isna().mean() * 100:.1f}% of 15-minute slots in this window are missing/masked "
               "(mostly overnight and off-season closures).")

    a, b = st.columns(2)
    hourly = obs.groupby(obs.index.hour).mean()
    a.plotly_chart(go.Figure(go.Bar(x=hourly.index, y=hourly.values, marker_color=COLORS["pred"]))
                   .update_layout(title="Average demand by hour of day", xaxis_title="Hour",
                                  yaxis_title=f"Mean {target}", height=330, margin=dict(t=50, b=10)),
                   width="stretch")
    monthly = obs.groupby(obs.index.month).sum()
    b.plotly_chart(go.Figure(go.Bar(x=monthly.index, y=monthly.values, marker_color="#0d9488"))
                   .update_layout(title="Seasonality: total volume by month", xaxis_title="Month",
                                  yaxis_title=target, height=330, margin=dict(t=50, b=10)),
                   width="stretch")
    heat = obs.groupby([obs.index.dayofweek, obs.index.hour]).mean().unstack()
    st.plotly_chart(go.Figure(go.Heatmap(z=heat.values, x=heat.columns,
                                         y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                         colorscale="Blues"))
                    .update_layout(title="Mean demand: day of week × hour", height=330, margin=dict(t=50, b=10)),
                    width="stretch")

# --------------------------------------------------------------------------- train
if not models:
    st.warning("Select at least one model in the sidebar.")
    st.stop()
try:
    bench = get_bench(data_id, target, years, gap, tuple(models), series)
except ValueError as e:
    st.error(str(e))
    st.stop()
res = bench["results"]
c1, c2 = bench["cuts"]
st.sidebar.success(f"Train → {c1:%d %b %Y}\n\nCalibrate → {c2:%d %b %Y}\n\nTest → end of data")
st.sidebar.caption("Chronological 70/10/20 split, no shuffling. Intervals are calibrated on the middle block "
                   "and every metric is computed on the unseen test block.")

# --------------------------------------------------------------------------- forecast explorer
with tab_fc:
    m1, m2, m3 = st.columns([2, 2, 3])
    model = m1.selectbox("Model", models, index=models.index("Random Forest") if "Random Forest" in models else 0)
    hlabel = m2.selectbox("Horizon", list(fc.HORIZONS), index=2)
    h = fc.HORIZONS[hlabel]
    mode = m3.radio("View", ["Day: predicted vs actual", "Single forecast origin", "Latest forecast (beyond data)"],
                    horizontal=True)
    r = res[(model, h)]

    def band(fig, df, lo, hi, color, name):
        fig.add_trace(go.Scatter(x=list(df.index) + list(df.index[::-1]), y=list(df[hi]) + list(df[lo][::-1]),
                                 fill="toself", fillcolor=color, line=dict(width=0), name=name, hoverinfo="skip"))

    if mode.startswith("Day"):
        days = sorted(set(r.index.date))
        peak_day = r["actual"].idxmax().date()
        day = st.date_input("Date (test period)", value=peak_day, min_value=days[0], max_value=days[-1])
        d = r[r.index.date == day]
        if d.empty:
            st.info("No forecastable intervals on this date (service closed or gap). Pick another day.")
        else:
            fig = go.Figure()
            band(fig, d, "lo95", "hi95", COLORS["band95"], "95% interval")
            band(fig, d, "lo80", "hi80", COLORS["band80"], "80% interval")
            fig.add_trace(go.Scatter(x=d.index, y=d["actual"], name="Actual", line=dict(color=COLORS["actual"], width=2)))
            fig.add_trace(go.Scatter(x=d.index, y=d["pred"], name=f"{model} forecast",
                                     line=dict(color=COLORS["pred"], width=2, dash="dot")))
            fig.add_hline(y=bench["thr"], line=dict(color=COLORS["peak"], dash="dash"),
                          annotation_text="Peak threshold (P95)")
            fig.update_layout(height=470, title=f"{target}: {hlabel}-ahead forecast vs actual · {day:%A %d %b %Y}",
                              xaxis_title="Target time (interval end)", yaxis_title=target,
                              hovermode="x unified", margin=dict(t=60, b=10))
            st.plotly_chart(fig, width="stretch")
            e = d["actual"] - d["pred"]
            k = st.columns(4)
            k[0].metric("MAE (day)", f"{e.abs().mean():.1f}")
            k[1].metric("RMSE (day)", f"{np.sqrt((e ** 2).mean()):.1f}")
            k[2].metric("95% coverage", f"{((d.actual >= d.lo95) & (d.actual <= d.hi95)).mean() * 100:.0f}%")
            k[3].metric("Peak actual vs forecast", f"{int(d.actual.max())} / {int(d.pred.max())}")

    elif mode.startswith("Single"):
        origins = r["origin"].sort_values()
        x1, x2 = st.columns(2)
        day = x1.date_input("Forecast issued on", value=origins.iloc[len(origins) // 2].date(),
                            min_value=origins.iloc[0].date(), max_value=origins.iloc[-1].date())
        tm = x2.time_input("Time of day", value=dt.time(14, 0), step=900)
        want = pd.Timestamp.combine(day, tm)
        pos = origins.searchsorted(want)
        origin = origins.iloc[min(pos, len(origins) - 1)]
        if abs(origin - want) > pd.Timedelta("2h"):
            st.info("No forecastable origin near that time (service closed or a gap). Showing the nearest one.")
        st.markdown(f"**Forecast issued at {origin:%a %d %b %Y %H:%M}** - what the model said would happen over the next 2 hours:")
        hist = series[origin - 12 * fc.STEP: origin]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist.values, name="Observed history",
                                   line=dict(color=COLORS["actual"], width=2)))
        rows = []
        for lab, hh in fc.HORIZONS.items():
            rr = res[(model, hh)]
            t = origin + hh * fc.STEP
            if t in rr.index:
                rows.append((lab, t, rr.loc[t]))
        if rows:
            ts = [t for _, t, _ in rows]
            pr = np.array([x["pred"] for *_, x in rows])
            lo = np.array([x["lo95"] for *_, x in rows])
            hi = np.array([x["hi95"] for *_, x in rows])
            fig.add_trace(go.Scatter(x=ts, y=pr, mode="markers+lines", name="Forecast",
                                     line=dict(color=COLORS["pred"], dash="dot"),
                                     error_y=dict(type="data", symmetric=False, array=hi - pr, arrayminus=pr - lo,
                                                  color=COLORS["pred"])))
            fig.add_trace(go.Scatter(x=ts, y=[x["actual"] for *_, x in rows], mode="markers", name="Actual",
                                     marker=dict(color=COLORS["actual"], size=11, symbol="diamond")))
            fig.update_layout(height=430, hovermode="x unified", yaxis_title=target, margin=dict(t=30, b=10))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(pd.DataFrame({
                "Horizon": [lab for lab, *_ in rows], "Target time": [f"{t:%H:%M}" for t in ts],
                "Forecast": pr.round(1), "95% low": lo.round(1), "95% high": hi.round(1),
                "Actual": [x["actual"] for *_, x in rows],
                "Inside 95% band": [("✅" if x["lo95"] <= x["actual"] <= x["hi95"] else "❌") for *_, x in rows],
            }), hide_index=True, width="stretch")
        else:
            st.info("No evaluated targets for this origin.")

    else:
        lf = fc.latest_forecast(bench, series, model)
        origin = lf["target"].iloc[0] - fc.STEP
        st.markdown(f"**Forward forecast from the last usable data point ({origin:%a %d %b %Y %H:%M})** "
                    f"using {model}. These times have no actuals yet.")
        hist = series[origin - 24 * fc.STEP: origin]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist.values, name="Observed history",
                                   line=dict(color=COLORS["actual"], width=2)))
        fig.add_trace(go.Scatter(x=lf["target"], y=lf["pred"], mode="markers+lines", name="Forecast",
                                 line=dict(color=COLORS["pred"], dash="dot"),
                                 error_y=dict(type="data", symmetric=False, array=lf["hi95"] - lf["pred"],
                                              arrayminus=lf["pred"] - lf["lo95"], color=COLORS["pred"])))
        fig.update_layout(height=430, hovermode="x unified", yaxis_title=target, margin=dict(t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(lf.assign(target=lf["target"].dt.strftime("%a %H:%M")).round(1)
                     .rename(columns={"pred": "Forecast", "lo95": "95% low", "hi95": "95% high",
                                      "lo80": "80% low", "hi80": "80% high", "target": "Target time",
                                      "horizon": "Horizon"}), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- comparison
with tab_cmp:
    all_k = pd.concat({m: fc.kpi_table(bench, m) for m in models}, names=["Model"]).reset_index(level=0)
    metric = st.radio("Metric", ["MAE", "RMSE", "MAPE (%)", "Forecast Accuracy (%)"], horizontal=True)
    fig = go.Figure()
    for m in models:
        k = all_k[all_k.Model == m]
        fig.add_trace(go.Scatter(x=k.Horizon, y=k[metric], mode="lines+markers", name=m))
    fig.update_layout(height=400, title=f"{metric} by forecast horizon (test period)", xaxis_title="Horizon",
                      yaxis_title=metric, margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

    hsel = st.selectbox("Horizon for the leaderboard", list(fc.HORIZONS), index=2, key="lb")
    lb = all_k[all_k.Horizon == hsel][["Model", "MAE", "RMSE", "MAPE (%)", "Forecast Accuracy (%)"]]
    lb = lb.sort_values("MAE").reset_index(drop=True)
    st.dataframe(lb.round(1), hide_index=True, width="stretch")
    best, base = lb.iloc[0], lb[lb.Model == "Naive"]
    if not base.empty and best.Model != "Naive":
        gain = (1 - best.MAE / base.MAE.iloc[0]) * 100
        st.success(f"At {hsel}, **{best.Model}** has the lowest MAE ({best.MAE:.1f}) - {gain:.0f}% better than the naive forecast.")
    st.caption("MAPE uses only intervals with ≥ 5 tickets (percentage error explodes on near-zero counts). "
               "Forecast Accuracy = 100 × (1 − Σ|error| / Σ actual).")

# --------------------------------------------------------------------------- KPIs
with tab_kpi:
    kmodel = st.selectbox("Model", models, index=models.index("Random Forest") if "Random Forest" in models else 0, key="km")
    kt = fc.kpi_table(bench, kmodel)
    lead, detected = fc.lead_time(bench, kmodel)
    top = st.columns(4)
    top[0].metric("Forecast accuracy (15 min)", f"{kt.iloc[0]['Forecast Accuracy (%)']:.1f}%")
    top[1].metric("Error drift (2 h vs 15 min)", f"{kt.iloc[-1]['Error Drift (%)']:+.1f}%")
    top[2].metric("Peak miss rate (1 h)", f"{kt.iloc[2]['Peak Miss Rate (%)']:.1f}%")
    top[3].metric("Avg forecast lead time", f"{lead:.0f} min", f"{detected:.0f}% of spikes flagged", delta_color="off")
    st.dataframe(kt.set_index("Horizon").round(1), width="stretch")
    st.caption(f"Peak = demand ≥ {bench['thr']:.0f} tickets per 15 min (95th percentile of the training period). "
               "A peak is *missed* if the forecast stays below that level. Lead time = the longest horizon (up to 2 h) "
               "at which the model already forecast a spike; note that baselines look good here only because spikes persist.")

    u1, u2 = st.columns(2)
    fig = go.Figure(go.Bar(x=kt.Horizon, y=kt["Conf. Band Width (95%)"], marker_color=COLORS["pred"]))
    u1.plotly_chart(fig.update_layout(title=f"{kmodel}: 95% band width widens with horizon", height=340,
                                      margin=dict(t=50, b=10)), width="stretch")
    hs = fc.HORIZONS[st.selectbox("Compare model confidence at", list(fc.HORIZONS), index=2, key="ch")]
    conf = pd.DataFrame({m: {"Band width": (res[(m, hs)].hi95 - res[(m, hs)].lo95).mean(),
                             "Coverage (%)": ((res[(m, hs)].actual >= res[(m, hs)].lo95) &
                                              (res[(m, hs)].actual <= res[(m, hs)].hi95)).mean() * 100}
                         for m in models}).T.round(1)
    u2.markdown("**Model confidence comparison** (narrower band at similar coverage = more confident)")
    u2.dataframe(conf, width="stretch")
    st.info("**Operational reading:** staff to the upper band edge for the next hour when a spike is plausible; "
            "use the point forecast for routine scheduling.")
