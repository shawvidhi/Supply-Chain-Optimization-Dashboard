"""
Simple Streamlit dashboard:
- Select Store/Dept
- Actual vs Forecasts (ARIMA + MLR)
- Quick reorder alert (toy rule)
- Metrics table
Run:
    streamlit run scripts/04_dashboard.py
"""

import numpy as np
import pandas as pd
import streamlit as st
from config import DATA_PROCESSED

st.set_page_config(page_title="Supply Chain Optimization Dashboard", layout="wide")
st.title("Supply Chain Optimization Dashboard")

@st.cache_data
def load_data():
    sales = pd.read_csv(DATA_PROCESSED / "sales_clean.csv", parse_dates=["Date"])
    fc    = pd.read_csv(DATA_PROCESSED / "forecasts.csv",  parse_dates=["Date"])
    met   = pd.read_csv(DATA_PROCESSED / "metrics.csv")
    return sales, fc, met

sales, fc, met = load_data()

# Filters
stores = sorted(sales["Store"].unique())
depts  = sorted(sales["Dept"].unique())
col1, col2 = st.columns(2)
with col1:
    store = st.selectbox("Select Store", stores, index=0)
with col2:
    dept  = st.selectbox("Select Department", depts, index=0)

st.subheader(f"Store {store} • Department {dept}")

ssub = sales[(sales["Store"]==store) & (sales["Dept"]==dept)].sort_values("Date")
fsub = fc[(fc["Store"]==store) & (fc["Dept"]==dept)].sort_values("Date")

st.write("**Actual vs Forecasts (last year)**")
chart_df = ssub[["Date","Weekly_Sales"]].merge(
    fsub[["Date","ARIMA_FC","MLR_FC"]],
    on="Date", how="left"
).tail(52)
chart_df = chart_df.set_index("Date")
st.line_chart(chart_df)

# Toy reorder signal: compare mean forecast vs 90th percentile of last 8 weeks
recent = ssub["Weekly_Sales"].tail(8)
thresh = np.nan if recent.empty else recent.quantile(0.9)
last_fc = fsub[["ARIMA_FC","MLR_FC"]].tail(1).mean(axis=1).values
if recent.size and last_fc.size:
    msg = f"Upcoming forecast ~{last_fc[0]:.0f} vs 90th percentile {thresh:.0f}"
    if last_fc[0] > thresh:
        st.error(f"**Reorder Alert:** {msg}")
    else:
        st.success(f"**No Alert:** {msg}")

st.write("### Model Metrics (all series)")
st.dataframe(met.sort_values(["Store","Dept"]).reset_index(drop=True), use_container_width=True)
