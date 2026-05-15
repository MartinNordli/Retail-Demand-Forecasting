"""Per-(store, family) 15-day forecast curve."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.components import error_banner, forecast_chart, store_family_picker
from streamlit_app.lib import api_client
from streamlit_app.lib.formatting import fmt_float, fmt_int


st.set_page_config(page_title="Forecast Explorer", layout="wide")
st.title("Forecast Explorer")
st.caption("Pick a store × family and inspect the 15-day forecast.")


with st.sidebar:
    st.header("Selection")
    store, family = store_family_picker.render("explorer")


try:
    health = api_client.get_health()
    response = api_client.get_forecast(store_nbr=store, family=family)
except api_client.APIUnavailable as e:
    error_banner.render(e)


points = response["forecast"]
df = pd.DataFrame(points)
df["date"] = pd.to_datetime(df["date"])
df["weekday"] = df["date"].dt.day_name()
df["is_weekend"] = df["date"].dt.weekday >= 5

total = df["sales"].sum()
mean = df["sales"].mean()
peak_idx = df["sales"].idxmax()
peak_date = df.loc[peak_idx, "date"]
peak_value = df.loc[peak_idx, "sales"]
wd_mean = df.loc[~df["is_weekend"], "sales"].mean()
we_mean = df.loc[df["is_weekend"], "sales"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total (15 d)", fmt_int(total))
c2.metric("Daily mean", fmt_float(mean))
c3.metric("Peak day", f"{peak_date.date()}", delta=fmt_int(peak_value))
c4.metric("Weekday vs weekend", fmt_float(wd_mean), delta=fmt_float(we_mean - wd_mean))


fig = forecast_chart.forecast_curve(points, title=f"Store {store} — {family}")
st.plotly_chart(fig, use_container_width=True)


left, right = st.columns([2, 1])
with left:
    st.subheader("Daily forecast")
    st.dataframe(
        df[["date", "weekday", "sales"]].rename(columns={"sales": "forecast"}),
        use_container_width=True, hide_index=True,
    )

with right:
    st.subheader("Top features (model)")
    feature_names = []
    st.info("Static feature list — SHAP-based driver attribution lands in Phase 5.")
    # The bundle metadata isn't exposed via /healthz beyond name+version, so
    # we render a Phase-5 placeholder rather than guessing feature names.
    st.write("See `bundle.json` `feature_names` for the full list.")
