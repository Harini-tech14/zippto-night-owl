"""Zippto Night Owl - Streamlit dashboard.

Run:  streamlit run dashboard/app.py
Data: data/processed/*.parquet (produced by src/data_cleaning.py +
src/unit_economics.py)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

st.set_page_config(page_title="Zippto Night Owl", layout="wide",
                   page_icon="🌙")


REQUIRED = ["orders_clean.parquet", "order_margins.parquet",
            "experiment_assignment.parquet", "customers.parquet"]


@st.cache_data
def load():
    missing = [f for f in REQUIRED if not (PROC / f).exists()]
    if missing:
        st.error(f"Missing processed data files: {missing}\n\n"
                 f"Expected under {PROC}. On Streamlit Community Cloud the "
                 "parquet files must be committed to the repo (they are NOT "
                 "regenerated there — data/raw is not deployed).")
        st.stop()
    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    margins = pd.read_parquet(PROC / "order_margins.parquet")
    exp = pd.read_parquet(PROC / "experiment_assignment.parquet")
    customers = pd.read_parquet(PROC / "customers.parquet")
    return orders, margins, exp, customers


orders, margins, exp, customers = load()

# delivered orders only, with margin columns
df = margins.merge(
    orders[["order_id", "customer_id", "promo_code", "source_system"]],
    on="order_id", how="left", suffixes=("", "_o"))
df["segment"] = np.where(df["is_night"], "Night", "Day")
df["period_label"] = np.where(df["is_since_launch"], "Since launch", "Pre-launch")

# ---------------- filters -------------------------------------------------
st.sidebar.header("Filters")
cities = sorted(df["city"].unique())
hour_bands = ["All"] + sorted(df["hour_band"].unique())
weeks = ["All"] + sorted(df["week"].unique())
groups = ["All", "free_delivery", "control"]

f_city = st.sidebar.multiselect("City", cities, default=cities)
f_band = st.sidebar.multiselect("Hour band", hour_bands[1:],
                                 default=hour_bands[1:])
f_week = st.sidebar.multiselect("Week", [str(w) for w in weeks[1:]],
                                 default=[str(w) for w in weeks[1:]])
f_grp = st.sidebar.multiselect("Experiment group", groups[1:],
                                default=groups[1:])
f_period = st.sidebar.radio("Period", ["Since launch", "All weeks"],
                            index=0)

f = df.copy()
if f_city:
    f = f[f["city"].isin(f_city)]
if f_band:
    f = f[f["hour_band"].isin(f_band)]
if f_week:
    f = f[f["week"].isin([int(w) for w in f_week])]
if f_grp != ["All"]:
    f = f.merge(exp[["customer_id", "experiment_group"]], on="customer_id",
                how="left")
    f = f[f["experiment_group"].isin(f_grp)]
if f_period == "Since launch":
    f = f[f["is_since_launch"]]

night = f[f["is_night"]]
day = f[~f["is_night"]]

# ---------------- KPIs ------------------------------------------------------
st.title("Zippto Night Owl — Late-Night Order Economics")
st.caption("Cleaned delivered orders · timestamps IST · night = 00:00–04:00 IST · "
           "since launch = on/after 28 Sep 2026")

c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
c1.metric("Orders", f"{len(f):,}")
c2.metric("GMV", f"₹{f['gmv'].sum()/1e7:.2f} Cr")
c3.metric("AOV", f"₹{f['gmv'].mean():,.0f}")
c4.metric("Margin / order", f"₹{f['margin'].mean():,.2f}",
          delta=f"night ₹{night['margin'].mean():,.0f}" if len(night) else None)
c5.metric("Night share", f"{100*len(night)/max(len(f),1):.1f}%")
cust_n = f.groupby("customer_id").size()
c6.metric("Repeat rate (all orders)", f"{100*(cust_n>1).mean():.1f}%")
night_cust = night.groupby("customer_id").size() if len(night) else pd.Series(dtype=int)
c7.metric("Night repeat rate", f"{100*(night_cust>1).mean():.1f}%" if len(night_cust) else "—")
c7.caption("customers with ≥2 night orders")
c8.metric("On-time %", f"{100*(f['delivered_minutes']<=f['promised_minutes']).mean():.1f}%")

st.divider()

# ---------------- charts -----------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    st.subheader("Orders by hour (IST)")
    h = f.groupby("hour_ist").size().reset_index(name="orders")
    h["is_night"] = (h.hour_ist < 4)
    fig = px.bar(h, x="hour_ist", y="orders", color="is_night",
                 color_discrete_map={True: "#7b2cbf", False: "#457b9d"},
                 labels={"hour_ist": "Hour (IST)", "orders": "Orders"})
    fig.update_layout(barmode="stack", height=340, showlegend=False)
    st.plotly_chart(fig, width="stretch")

with col2:
    st.subheader("Night vs day — key metrics")
    comp = pd.DataFrame({
        "segment": ["Night", "Day"],
        "orders": [len(night), len(day)],
        "AOV (₹)": [night["gmv"].mean(), day["gmv"].mean()],
        "Margin/order (₹)": [night["margin"].mean(), day["margin"].mean()],
        "On-time %": [100 * (night["delivered_minutes"] <= night["promised_minutes"]).mean(),
                      100 * (day["delivered_minutes"] <= day["promised_minutes"]).mean()],
    })
    metric = st.selectbox("Metric", ["orders", "AOV (₹)", "Margin/order (₹)", "On-time %"])
    fig = px.bar(comp, x="segment", y=metric, color="segment",
                 color_discrete_map={"Night": "#7b2cbf", "Day": "#457b9d"},
                 text=comp[metric].round(1).astype(str))
    fig.update_layout(height=340, showlegend=False)
    st.plotly_chart(fig, width="stretch")

col3, col4 = st.columns(2)
with col3:
    st.subheader("Contribution margin by city")
    cm = (f.groupby(["city", "segment"], as_index=False)["margin"]
          .mean().pivot(index="city", columns="segment", values="margin"))
    fig = px.bar(cm.reset_index().melt(id_vars="city"), x="city", y="value",
                 color="segment", barmode="group",
                 color_discrete_map={"Night": "#7b2cbf", "Day": "#457b9d"},
                 labels={"value": "Margin / order (₹)", "city": ""})
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

with col4:
    st.subheader("Weekly orders: night vs day")
    wk = f.groupby(["week", "segment"]).size().reset_index(name="orders")
    fig = px.line(wk, x="week", y="orders", color="segment",
                  color_discrete_map={"Night": "#7b2cbf", "Day": "#457b9d"})
    fig.update_layout(height=340)
    st.plotly_chart(fig, width="stretch")

col5, col6 = st.columns(2)
with col5:
    st.subheader("Refund rate by segment")
    # refund_net_revenue is already netted onto the parent delivered order
    ref = (f.groupby("segment")["refund_net_revenue"].sum()
           / f.groupby("segment")["gmv"].sum() * -100).reset_index()
    ref.columns = ["segment", "refund_rate_pct"]
    fig = px.bar(ref, x="segment", y="refund_rate_pct", color="segment",
                 color_discrete_map={"Night": "#7b2cbf", "Day": "#457b9d"},
                 text=ref["refund_rate_pct"].round(2).astype(str))
    fig.update_layout(height=340, showlegend=False,
                      yaxis_title="Refunded GMV / GMV (%)")
    st.plotly_chart(fig, width="stretch")

with col6:
    st.subheader("Experiment: night orders per assigned user")
    eu = exp.merge(
        df[df["is_night"] & df["is_since_launch"]]
        .groupby("customer_id").size().rename("night_orders"),
        left_on="customer_id", right_index=True, how="left")
    eu["night_orders"] = eu["night_orders"].fillna(0)
    per = eu.groupby("experiment_group")["night_orders"].mean().reset_index()
    fig = px.bar(per, x="experiment_group", y="night_orders", color="experiment_group",
                 text=per["night_orders"].round(3).astype(str))
    fig.update_layout(height=340, showlegend=False,
                      yaxis_title="Night orders / assigned user",
                      xaxis_title="")
    st.plotly_chart(fig, width="stretch")

st.subheader("Night demand — history + 4-week forecast")
fc_path = ROOT / "reports" / "forecast_4week.csv"
if fc_path.exists():
    fc = pd.read_csv(fc_path, parse_dates=["date"])
    hist = (df[df["is_night"] & df["is_since_launch"]]
            .groupby("order_date").size().rename("orders"))
    hist.index = pd.to_datetime(hist.index)
    hist = hist.rename_axis("date").reset_index()
    fig = px.line(hist, x="date", y="orders", line_shape="linear")
    fig.update_traces(name="Actual", showlegend=True)
    fig.add_scatter(
        x=list(pd.concat([hist["date"].tail(1), fc["date"]])),
        y=list(pd.concat([hist["orders"].tail(1),
                          fc["night_orders_forecast"]])),
        mode="lines", name="Forecast", line=dict(dash="dash"),
        showlegend=True)
    fig.add_scatter(
        x=list(pd.concat([fc["date"], fc["date"].iloc[::-1]])),
        y=list(pd.concat([fc["pi95_upper"], fc["pi95_lower"].iloc[::-1]])),
        fill="toself", fillcolor="rgba(123,44,191,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="95% PI", showlegend=True)
    fig.update_layout(height=320, xaxis_title="", yaxis_title="Night orders / day")
    st.plotly_chart(fig, width="stretch")
    fs = json.loads((ROOT / "reports" / "forecast_summary.json").read_text())
    st.caption(f"Holt-Winters (weekly seasonality). 4-week forecast: "
               f"**{fs['forecast_4w_total']:,.0f}** night orders "
               f"({fs['vs_last28d_pct']:+.1f}% vs last 28 days). "
               f"{fs['caveat']}")
else:
    st.info("Run `python src/forecast.py` to generate the forecast.")

st.divider()

# ---------------- drill-downs --------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["City", "Store / hour band", "Order-level", "Ask the Data"])

with tab1:
    st.subheader("City summary")
    city = (f.groupby("city").agg(
        orders=("order_id", "size"), gmv=("gmv", "sum"), aov=("gmv", "mean"),
        margin_per_order=("margin", "mean"),
        night_share=("is_night", "mean"),
        on_time=("delivered_minutes", lambda s: np.nan)).reset_index())
    city["on_time_pct"] = f.assign(
        ot=(f["delivered_minutes"] <= f["promised_minutes"]).astype(float)
    ).groupby("city")["ot"].mean().values * 100
    city = city.sort_values("gmv", ascending=False)
    st.dataframe(city.style.format({
        "gmv": "{:,.0f}", "aov": "{:,.0f}", "margin_per_order": "{:,.2f}",
        "night_share": "{:.1%}", "on_time_pct": "{:.1f}%"}),
        width="stretch", hide_index=True)

with tab2:
    st.subheader("Margin by hour band")
    hb = (f.groupby("hour_band").agg(
        orders=("order_id", "size"), margin_per_order=("margin", "mean"),
        night_share=("is_night", "mean")).reset_index()
        .sort_values("hour_band"))
    st.dataframe(hb.style.format({
        "margin_per_order": "{:,.2f}", "night_share": "{:.1%}"}),
        width="stretch", hide_index=True)

with tab3:
    st.subheader("Order-level extract (filtered)")
    cols = ["order_id", "customer_id", "city", "store_id", "created_at_ist",
            "hour_ist", "is_night", "segment", "gmv", "discount",
            "delivery_fee", "margin", "delivered_minutes", "promised_minutes"]
    st.dataframe(f[cols].sort_values("created_at_ist", ascending=False)
                 .head(500), width="stretch", hide_index=True)
    st.download_button("Download filtered orders (CSV)",
                       f[cols].to_csv(index=False),
                       "night_owl_orders.csv", "text/csv")

with tab4:
    st.subheader("Ask the Data")
    st.caption("Ask a question in plain English — GenAI writes a SQL query, "
               "DuckDB runs it on the cleaned data, and the AI explains the "
               "verified result. Every number comes from the database.")

    provider = os.environ.get("ASK_PROVIDER", "gemini")
    key_name = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY"}.get(provider)
    has_key = bool(key_name and os.environ.get(key_name))

    if not has_key:
        st.info("Set `ASK_PROVIDER` and the matching API key "
                f"(`{key_name}`) in Streamlit Secrets to enable. "
                "Provider-agnostic: gemini | openai | anthropic.")
    else:
        st.caption(f"Provider: `{provider}`")
        if "chat" not in st.session_state:
            st.session_state.chat = []
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sql"):
                    with st.expander("SQL used"):
                        st.code(msg["sql"], language="sql")
        if q := st.chat_input("e.g. Which city loses the most money at night?"):
            st.session_state.chat.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Querying the data..."):
                    try:
                        sys.path.insert(0, str(ROOT / "src"))
                        import ask_data
                        period_key = ("since_launch" if f_period == "Since launch"
                                      else "all")
                        history = st.session_state.get("chat_history", [])
                        out = ask_data.answer(q, period=period_key,
                                              history=history)
                    except Exception as e:
                        out = None
                        err = str(e)
                        timeout = "exceeded the" in err and "budget" in err
                if out is None:
                    if timeout:
                        st.warning(f"{err} The AI provider was too slow — "
                                   "please try again.")
                    else:
                        st.error(f"Could not answer: {err}")
                    st.session_state.chat.append(
                        {"role": "assistant", "content": f"Error: {err}"})
                else:
                    st.markdown(out["explanation"])
                    if out.get("model") or out.get("period"):
                        tm = ask_data.last_timings()
                        speed = (f" · {tm['total_ms']:.0f} ms"
                                 + (" (cached)" if tm.get("cache_hit") else ""))
                        st.caption(
                            f"Period: `{out.get('period', 'since_launch')}` · "
                            f"LLM: `{out.get('model')}` · SQL executed on "
                            f"cleaned data via DuckDB{speed}")
                        with st.expander("Performance"):
                            st.json({k: v for k, v in tm.items()})
                    if out.get("result") is not None and len(out["result"]):
                        st.dataframe(out["result"], width="stretch",
                                     hide_index=True)
                    if out.get("sql"):
                        with st.expander("SQL used"):
                            st.code(out["sql"], language="sql")
                    hist = st.session_state.setdefault("chat_history", [])
                    hist.append({"role": "user", "content": q})
                    hist.append({"role": "assistant",
                                 "content": out["explanation"]})
                    del hist[:-12]
                    st.session_state.chat.append({
                        "role": "assistant", "content": out["explanation"],
                        "sql": out["sql"]})
