"""Replenishment Planner.

Lead-time / service-level controls + inventory upload live in the right
action panel. KPI strip renders full-width above the column split.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from streamlit_app.components import (
    bottom_tabs,
    error_banner,
    inventory_uploader,
    kpi_card,
    page_header,
    right_panel,
    sidebar_brand,
)
from streamlit_app.lib import api_client, charts, theme  # noqa: F401
from streamlit_app.lib.formatting import fmt_int
from streamlit_app.lib.styles import apply_global_styles
from streamlit_app.lib.theme import CHART_HEIGHT_MD, COLORS


_REASON_COLORS = {
    "order": COLORS["accent"],
    "sufficient_stock": COLORS["info"],
    "structural_zero": COLORS["text_dim"],
}


st.set_page_config(page_title="Replenishment Planner", layout="wide")
apply_global_styles()
sidebar_brand.render()


page_header.render(
    title="Replenishment Planner",
    subtitle="Per-(store, family) order quantities — standard inventory equation.",
)


lead_time_days = st.session_state.get("repl_lead", 3)
service_level = st.session_state.get("repl_sl", 0.95)
inventory = None  # uploader returns None on first run before the widget renders


try:
    response = api_client.post_replenish(
        inventory=inventory,
        lead_time_days=lead_time_days,
        service_level=service_level,
    )
except api_client.APIUnavailable as e:
    error_banner.render(e)


df = pd.DataFrame(response["rows"])
counts = df["reason_code"].value_counts().to_dict()
total_reco = df["recommended_order"].sum()


# ----- KPI strip (full width) -----
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card.render("Pairs to order", fmt_int(counts.get("order", 0)),
                    icon="🛒",
                    delta=f"of {fmt_int(len(df))}",
                    delta_direction="up" if counts.get("order", 0) > 0 else "neutral")
with c2:
    kpi_card.render("Sufficient stock", fmt_int(counts.get("sufficient_stock", 0)),
                    icon="✓", delta_direction="neutral")
with c3:
    kpi_card.render("Structural zero", fmt_int(counts.get("structural_zero", 0)),
                    icon="🛑", delta_direction="neutral")
with c4:
    kpi_card.render("Total recommended", fmt_int(total_reco),
                    icon="∑", delta="units to order", delta_direction="up")


st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

# ----- Main chart + right panel -----
main_col, panel_col = st.columns([2, 1], gap="large")

with main_col:
    with st.container(border=True):
        st.markdown(
            '<div style="display:flex;justify-content:space-between;align-items:center;padding:14px 18px 0 18px;">'
            '<div style="font-size:16px;font-weight:600;color:var(--text);">Days of cover after order</div>'
            '<div style="font-size:12px;color:var(--text-dim);">Capped at 60</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        cov_df = df[df["days_of_cover_after_order"] < 60].copy()
        fig = px.histogram(
            cov_df, x="days_of_cover_after_order", color="reason_code", nbins=40,
            color_discrete_map=_REASON_COLORS,
        )
        fig.update_layout(height=CHART_HEIGHT_MD)
        charts.show(fig)

with panel_col:
    with right_panel.open(
        eyebrow="Controls",
        title="Inventory parameters",
        subtitle="Tune lead time and service level; optionally upload a real snapshot.",
    ):
        st.slider("Lead time (days)", 1, 14, 3, key="repl_lead")
        st.slider("Service level", 0.80, 0.99, 0.95, step=0.01, key="repl_sl")
        right_panel.divider()
        inventory = inventory_uploader.render("repl")


# ----- Bottom tabs -----
st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)
table_cols = [
    "store_nbr", "family", "recommended_order",
    "forecast_lead_time_demand", "safety_stock",
    "on_hand", "on_order", "days_of_cover_after_order",
    "lead_time_days", "service_level", "demand_std",
]
bottom_tabs.render(
    {
        "Orders": df[df["reason_code"] == "order"],
        "Sufficient stock": df[df["reason_code"] == "sufficient_stock"],
        "Structural zero": df[df["reason_code"] == "structural_zero"],
    },
    columns=table_cols,
    download_name="orders",
)
