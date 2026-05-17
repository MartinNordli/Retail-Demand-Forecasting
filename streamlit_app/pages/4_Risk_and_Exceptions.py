"""Top-N priority queue with adjustable signal weights.

Weight sliders + Top-N live in the right action panel. KPI strip renders
full-width above the column split.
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
    "stockout_risk": COLORS["warn"],
    "volume": COLORS["accent"],
    "uncertainty": "#A78BFA",
    "wow_change": COLORS["info"],
}


st.set_page_config(page_title="Risk & Exceptions", layout="wide")
apply_global_styles()
sidebar_brand.render()


page_header.render(
    title="Risk & Exceptions",
    subtitle="Composite priority across volume, uncertainty, week-over-week change, and stockout risk.",
)


top = st.session_state.get("exc_top", 50)
w_volume = st.session_state.get("exc_w_vol", 0.2)
w_uncertainty = st.session_state.get("exc_w_unc", 0.2)
w_wow = st.session_state.get("exc_w_wow", 0.2)
w_stockout = st.session_state.get("exc_w_stk", 0.4)
inventory = None


try:
    response = api_client.post_exceptions(
        inventory=inventory, top=top,
        weight_volume=w_volume, weight_uncertainty=w_uncertainty,
        weight_wow_change=w_wow, weight_stockout_risk=w_stockout,
    )
except api_client.APIUnavailable as e:
    error_banner.render(e)


df = pd.DataFrame(response["rows"])
counts = df["top_reason"].value_counts().to_dict()


# ----- KPI strip (full width) -----
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card.render("Stockout-risk-led", fmt_int(counts.get("stockout_risk", 0)),
                    icon="⚠️",
                    delta_direction="down" if counts.get("stockout_risk", 0) > 0 else "neutral")
with c2:
    kpi_card.render("Volume-led", fmt_int(counts.get("volume", 0)),
                    icon="📈", delta_direction="neutral")
with c3:
    kpi_card.render("Uncertainty-led", fmt_int(counts.get("uncertainty", 0)),
                    icon="～", delta_direction="neutral")
with c4:
    kpi_card.render("WoW-change-led", fmt_int(counts.get("wow_change", 0)),
                    icon="↔", delta_direction="neutral")


st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

# ----- Main chart + right panel -----
main_col, panel_col = st.columns([2, 1], gap="large")

with main_col:
    with st.container(border=True):
        st.markdown(
            '<div style="display:flex;justify-content:space-between;align-items:center;padding:14px 18px 0 18px;">'
            '<div style="font-size:16px;font-weight:600;color:var(--text);">Composite priority by pair</div>'
            '<div style="font-size:12px;color:var(--text-dim);">Top of queue first</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        plot_df = df.copy()
        plot_df["pair"] = plot_df["store_nbr"].astype(str) + " · " + plot_df["family"]
        fig = px.bar(
            plot_df, x="priority", y="pair", color="top_reason", orientation="h",
            color_discrete_map=_REASON_COLORS,
        )
        fig.update_layout(yaxis=dict(autorange="reversed"), height=max(400, 18 * len(plot_df)))
        charts.show(fig)

with panel_col:
    with right_panel.open(
        eyebrow="Signal weights",
        title="Composite priority",
        subtitle="Drag to re-rank. Weights normalise automatically.",
    ):
        st.slider("Top N", 5, 200, 50, key="exc_top")
        st.slider("Volume", 0.0, 1.0, 0.2, step=0.05, key="exc_w_vol")
        st.slider("Uncertainty", 0.0, 1.0, 0.2, step=0.05, key="exc_w_unc")
        st.slider("WoW change", 0.0, 1.0, 0.2, step=0.05, key="exc_w_wow")
        st.slider("Stockout risk", 0.0, 1.0, 0.4, step=0.05, key="exc_w_stk")
        total_w = w_volume + w_uncertainty + w_wow + w_stockout
        if total_w <= 0:
            st.error("Weights must sum to a positive value.")
            st.stop()
        right_panel.divider()
        right_panel.stat("Volume", f"{w_volume/total_w:.2f}")
        right_panel.stat("Uncertainty", f"{w_uncertainty/total_w:.2f}")
        right_panel.stat("WoW change", f"{w_wow/total_w:.2f}")
        right_panel.stat("Stockout", f"{w_stockout/total_w:.2f}")
        right_panel.divider()
        inventory = inventory_uploader.render("exc")


# ----- Bottom tabs -----
queue_cols = [
    "priority", "store_nbr", "family", "top_reason",
    "score_volume", "score_uncertainty",
    "score_wow_change", "score_stockout_risk",
    "on_hand", "on_order", "demand_std", "total_forecast",
]
st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)
bottom_tabs.render(
    {
        "Stockout": df[df["top_reason"] == "stockout_risk"],
        "Volume": df[df["top_reason"] == "volume"],
        "Uncertainty": df[df["top_reason"] == "uncertainty"],
        "WoW change": df[df["top_reason"] == "wow_change"],
    },
    columns=queue_cols,
    download_name="exceptions",
)
