"""Per-(store, family) 15-day forecast curve.

Streamlit's rerun model lets us read the store/family from session_state at
the top of the script even though the widgets that set them are rendered
further down — that way the KPI strip can render full-width above the
two-column split.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.components import (
    bottom_tabs,
    error_banner,
    forecast_chart,
    kpi_card,
    page_header,
    right_panel,
    sidebar_brand,
)
from streamlit_app.lib import api_client, charts, theme  # noqa: F401
from streamlit_app.lib.formatting import fmt_float, fmt_int
from streamlit_app.lib.styles import apply_global_styles


st.set_page_config(page_title="Forecast Explorer", layout="wide")
apply_global_styles()
sidebar_brand.render()


page_header.render(
    title="Forecast Explorer",
    subtitle="Inspect the next-15-day curve for a single store × family pair.",
)


try:
    pairs_data = api_client.list_pairs()["pairs"]
except api_client.APIUnavailable as e:
    error_banner.render(e)

stores = sorted({p["store_nbr"] for p in pairs_data})
families_by_store: dict[int, list[str]] = {}
for p in pairs_data:
    families_by_store.setdefault(p["store_nbr"], []).append(p["family"])
for s in families_by_store:
    families_by_store[s].sort()

# Resolve current selection from session_state with sensible defaults
default_store = stores[0]
store = st.session_state.get("explorer_store", default_store)
if store not in stores:
    store = default_store
available_families = families_by_store.get(store, [])
default_family = available_families[0] if available_families else ""
family = st.session_state.get("explorer_family", default_family)
if family not in available_families:
    family = default_family


try:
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


# ----- KPI strip (full width) -----
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card.render("Total (15 d)", fmt_int(total), icon="∑",
                    spark_values=df["sales"].tolist(),
                    delta_direction="neutral")
with c2:
    kpi_card.render("Daily mean", fmt_float(mean), icon="x̄",
                    delta_direction="neutral")
with c3:
    kpi_card.render("Peak day", peak_date.strftime("%b %d"), icon="🔺",
                    delta=fmt_int(peak_value), delta_direction="up")
with c4:
    diff = we_mean - wd_mean
    kpi_card.render("Weekday mean", fmt_float(wd_mean), icon="📆",
                    delta=f"WE Δ {fmt_float(diff)}",
                    delta_direction="up" if diff >= 0 else "down")


st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

# ----- Main chart + right panel -----
main_col, panel_col = st.columns([2, 1], gap="large")

with main_col:
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;padding:14px 18px 0 18px;">'
            f'<div style="font-size:16px;font-weight:600;color:var(--text);">Store {store} — {family}</div>'
            f'<div style="font-size:12px;color:var(--text-dim);">Predicted units sold per day · 15-day horizon</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fig = forecast_chart.forecast_curve(points, title="")
        charts.show(fig)

with panel_col:
    with right_panel.open(
        eyebrow="Selection",
        title="Pick a pair",
        subtitle="Switch store × family to update everything above.",
    ):
        st.selectbox("Store", stores, key="explorer_store")
        st.selectbox("Family", families_by_store[store], key="explorer_family")
        right_panel.divider()
        right_panel.stat("Total (15 d)", fmt_int(total))
        right_panel.stat("Peak", peak_date.strftime("%b %d"))


# ----- Bottom tabs -----
weekday_summary = (
    df.groupby("weekday", sort=False)["sales"]
      .agg(["mean", "sum", "count"]).reset_index()
      .rename(columns={"mean": "daily_mean", "sum": "total", "count": "days"})
)
weekend_summary = pd.DataFrame({
    "bucket": ["Weekday", "Weekend"],
    "daily_mean": [wd_mean, we_mean],
    "days": [int((~df["is_weekend"]).sum()), int(df["is_weekend"].sum())],
})

st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)
bottom_tabs.render(
    {
        "Daily": df[["date", "weekday", "sales"]].rename(columns={"sales": "forecast"}),
        "By weekday": weekday_summary,
        "Weekday vs weekend": weekend_summary,
    },
    download_name=f"forecast_{store}_{family.replace(' ', '_')}",
)
