"""ForecastOps demand-planner — Home.

Four KPI tiles, one daily-total chart, and links to the four detail pages.
All data comes from the FastAPI surface; the page does no recomputation.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.components import error_banner, forecast_chart, kpi_card
from streamlit_app.lib import api_client
from streamlit_app.lib.formatting import fmt_int, fmt_pct, fmt_rmsle


st.set_page_config(page_title="ForecastOps", layout="wide")

st.title("ForecastOps for Retail")
st.caption("Demand-planner dashboard — consumes the Phase 3 FastAPI surface")


try:
    health = api_client.get_health()
    baseline = api_client.post_scenario(
        name="home_baseline",
        promo_intensity=1.0, demand_uplift=1.0,
        holiday_sensitivity=1.0, oil_stress=1.0,
    )
    replenish = api_client.post_replenish(inventory=None, lead_time_days=None, service_level=None)
    exceptions = api_client.post_exceptions(
        inventory=None, top=10,
        weight_volume=0.2, weight_uncertainty=0.2,
        weight_wow_change=0.2, weight_stockout_risk=0.4,
    )
except api_client.APIUnavailable as e:
    error_banner.render(e)


total_forecast = sum(baseline["daily_baseline"])
order_rows = [r for r in replenish["rows"] if r["reason_code"] == "order"]
open_orders = len(order_rows)
risk_rows = exceptions["rows"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card.render("Total 15-day forecast", fmt_int(total_forecast),
                    help="Sum across all stores × families of the daily baseline forecast.")
with c2:
    kpi_card.render("Top-10 risks (max priority)",
                    f"{max((r['priority'] for r in risk_rows), default=0.0):.2f}",
                    help="Highest composite priority among the top 10 pairs.")
with c3:
    kpi_card.render("Last-run accuracy (CV RMSLE)",
                    fmt_rmsle(health.get("cv_rmsle")),
                    help="Pooled cross-validation RMSLE from the saved bundle.")
with c4:
    kpi_card.render("Open recommendations", fmt_int(open_orders),
                    help="Pairs where the synthetic-inventory plan recommends an order.")

st.divider()

left, right = st.columns([2, 1])

with left:
    st.subheader("15-day forecast — all stores × families")
    fig = forecast_chart.daily_total(
        dates=baseline["dates"], values=baseline["daily_baseline"],
        title="Daily total baseline forecast",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top-10 risk queue")
    risk_df = pd.DataFrame(risk_rows)[["priority", "store_nbr", "family", "top_reason"]]
    st.dataframe(risk_df, use_container_width=True, hide_index=True)

with right:
    st.subheader("Detail pages")
    st.page_link("pages/1_Forecast_Explorer.py", label="**Forecast Explorer**",
                 help="Per-(store, family) 15-day curve")
    st.page_link("pages/2_Replenishment_Planner.py", label="**Replenishment Planner**",
                 help="Recommended orders + inventory upload")
    st.page_link("pages/3_Scenario_Simulator.py", label="**Scenario Simulator**",
                 help="What-if forecasts (promo, oil, uplift, holiday)")
    st.page_link("pages/4_Risk_and_Exceptions.py", label="**Risk & Exceptions**",
                 help="Ranked queue with adjustable signal weights")

    st.divider()
    st.subheader("Bundle")
    st.caption(f"Path: `{health['bundle']}`")
    st.caption(f"Trained at: {health.get('trained_at') or '—'}")
    st.caption(f"Version: {health['forecastops_version']}")
    if st.button("Refresh data"):
        api_client.clear_all_caches()
        st.rerun()


with st.expander("Top-10 risk delta breakdown"):
    full_df = pd.DataFrame(risk_rows)
    st.dataframe(
        full_df[["priority", "store_nbr", "family", "top_reason",
                 "score_volume", "score_uncertainty",
                 "score_wow_change", "score_stockout_risk"]],
        use_container_width=True, hide_index=True,
    )
