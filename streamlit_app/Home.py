"""ForecastOps demand-planner — Home dashboard.

Layout (matches the SaaS reference):
- top: 4 KPI cards with inline sparklines
- middle: main forecast chart (2 cols) + right "Next priority" action panel
- bottom: tabbed replenishment table (Orders / Sufficient / Structural zero)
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
from streamlit_app.lib.formatting import fmt_float, fmt_int, fmt_rmsle
from streamlit_app.lib.styles import apply_global_styles


st.set_page_config(page_title="ForecastOps", layout="wide")
apply_global_styles()
sidebar_brand.render()


page_header.render(
    title="Demand planning",
    subtitle="Here's a quick summary of the next 15 days across all stores.",
)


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


daily_baseline = baseline["daily_baseline"]
total_forecast = sum(daily_baseline)
risk_rows = exceptions["rows"]
max_priority = max((r["priority"] for r in risk_rows), default=0.0)
order_rows = [r for r in replenish["rows"] if r["reason_code"] == "order"]
open_orders = len(order_rows)
total_units = sum(r["recommended_order"] for r in order_rows)

# ----- KPI strip -----
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card.render(
        "Total 15-day forecast", fmt_int(total_forecast),
        icon="📦",
        delta=f"{len(replenish['rows'])} pairs",
        delta_direction="neutral",
        spark_values=daily_baseline,
        help="Sum across all stores × families of the daily baseline forecast.",
    )
with c2:
    risk_series = [r["priority"] for r in risk_rows]
    kpi_card.render(
        "Top risk score", f"{max_priority:.2f}",
        icon="⚠️",
        delta=f"{len(risk_rows)} flagged",
        delta_direction="down" if max_priority > 0.7 else "neutral",
        spark_values=risk_series if risk_series else None,
        help="Highest composite priority among the top 10 pairs.",
    )
with c3:
    cv = health.get("cv_rmsle")
    kpi_card.render(
        "Last-run accuracy", fmt_rmsle(cv),
        icon="🎯",
        delta="CV RMSLE",
        delta_direction="up" if (cv is not None and cv < 0.40) else "neutral",
        help="Pooled cross-validation RMSLE from the saved bundle.",
    )
with c4:
    kpi_card.render(
        "Open recommendations", fmt_int(open_orders),
        icon="🛒",
        delta=f"{fmt_int(total_units)} units",
        delta_direction="up",
        help="Pairs where the synthetic-inventory plan recommends an order.",
    )

st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

# ----- Main grid: chart + right panel -----
main_col, panel_col = st.columns([2, 1], gap="large")

with main_col:
    with st.container(border=True):
        st.markdown(
            '<div style="display:flex;justify-content:space-between;align-items:center;padding:14px 18px 0 18px;">'
            '<div style="font-size:16px;font-weight:600;color:var(--text);">15-day forecast — all stores × families</div>'
            '<div style="font-size:12px;color:var(--text-dim);">Predicted units sold per day · baseline</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        fig = forecast_chart.daily_total(
            dates=baseline["dates"], values=daily_baseline, title="",
        )
        charts.show(fig)

with panel_col:
    top_risk = risk_rows[0] if risk_rows else None
    top_pair_label = (
        f"Store {top_risk['store_nbr']} · {top_risk['family']}"
        if top_risk else "—"
    )
    top_replenish = None
    if top_risk:
        for r in replenish["rows"]:
            if (r["store_nbr"] == top_risk["store_nbr"]
                    and r["family"] == top_risk["family"]):
                top_replenish = r
                break

    with right_panel.open(
        eyebrow="Next priority",
        title=top_pair_label,
        subtitle=(
            f"Priority {top_risk['priority']:.2f} · top reason: {top_risk['top_reason']}"
            if top_risk else None
        ),
    ):
        if top_replenish:
            right_panel.stat("On hand", fmt_int(top_replenish["on_hand"]))
            right_panel.stat("On order", fmt_int(top_replenish["on_order"]))
            right_panel.stat("Demand σ", fmt_float(top_replenish["demand_std"]))
            right_panel.stat(
                "Lead time", f"{int(top_replenish['lead_time_days'])} days"
            )
            right_panel.divider()
            right_panel.cta(
                "Recommended order", f"{fmt_int(top_replenish['recommended_order'])} units"
            )
        else:
            st.caption("No risks flagged.")

        st.page_link(
            "pages/2_Replenishment_Planner.py",
            label="View full plan →",
            use_container_width=True,
        )

# ----- Bottom tabs -----
st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

replenish_df = pd.DataFrame(replenish["rows"])
table_cols = [
    "store_nbr", "family", "recommended_order",
    "forecast_lead_time_demand", "safety_stock",
    "on_hand", "on_order", "days_of_cover_after_order",
    "lead_time_days", "service_level", "demand_std",
]
bottom_tabs.render(
    {
        "Orders": replenish_df[replenish_df["reason_code"] == "order"],
        "Sufficient stock": replenish_df[replenish_df["reason_code"] == "sufficient_stock"],
        "Structural zero": replenish_df[replenish_df["reason_code"] == "structural_zero"],
    },
    columns=table_cols,
    download_name="replenish",
)
