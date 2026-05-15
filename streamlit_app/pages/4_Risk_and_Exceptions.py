"""Top-N priority queue with adjustable signal weights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from streamlit_app.components import error_banner, inventory_uploader
from streamlit_app.lib import api_client
from streamlit_app.lib.formatting import fmt_int


st.set_page_config(page_title="Risk & Exceptions", layout="wide")
st.title("Risk & Exceptions")
st.caption("Composite priority across volume, uncertainty, week-over-week change, and stockout risk.")


with st.sidebar:
    st.header("Controls")
    top = st.slider("Top N", 5, 200, 50)
    st.divider()
    st.subheader("Signal weights")
    w_volume = st.slider("Volume", 0.0, 1.0, 0.2, step=0.05)
    w_uncertainty = st.slider("Uncertainty", 0.0, 1.0, 0.2, step=0.05)
    w_wow = st.slider("WoW change", 0.0, 1.0, 0.2, step=0.05)
    w_stockout = st.slider("Stockout risk", 0.0, 1.0, 0.4, step=0.05)
    total_w = w_volume + w_uncertainty + w_wow + w_stockout
    if total_w <= 0:
        st.error("Weights must sum to a positive value.")
        st.stop()
    st.caption(
        f"Normalised: volume={w_volume/total_w:.2f}, uncertainty={w_uncertainty/total_w:.2f}, "
        f"wow={w_wow/total_w:.2f}, stockout={w_stockout/total_w:.2f}"
    )
    inventory = inventory_uploader.render("exc")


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

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stockout-risk-led", fmt_int(counts.get("stockout_risk", 0)))
c2.metric("Volume-led", fmt_int(counts.get("volume", 0)))
c3.metric("Uncertainty-led", fmt_int(counts.get("uncertainty", 0)))
c4.metric("WoW-change-led", fmt_int(counts.get("wow_change", 0)))


tab1, tab2 = st.tabs(["Priority ranking", "Signal breakdown (top 20)"])

with tab1:
    plot_df = df.copy()
    plot_df["pair"] = plot_df["store_nbr"].astype(str) + " · " + plot_df["family"]
    fig = px.bar(
        plot_df, x="priority", y="pair", color="top_reason", orientation="h",
        title="Composite priority by pair",
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), height=max(400, 20 * len(plot_df)))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    head = df.head(20).copy()
    head["pair"] = head["store_nbr"].astype(str) + " · " + head["family"]
    melted = head.melt(
        id_vars=["pair"],
        value_vars=["score_volume", "score_uncertainty",
                    "score_wow_change", "score_stockout_risk"],
        var_name="signal", value_name="score",
    )
    fig = px.bar(
        melted, x="pair", y="score", color="signal", barmode="stack",
        title="Score components — top 20",
    )
    fig.update_layout(height=500, xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


st.subheader("Full queue")
cols = [
    "priority", "store_nbr", "family", "top_reason",
    "score_volume", "score_uncertainty",
    "score_wow_change", "score_stockout_risk",
    "on_hand", "on_order", "demand_std", "total_forecast",
]
st.dataframe(df[cols], use_container_width=True, hide_index=True)

csv = df[cols].to_csv(index=False).encode("utf-8")
st.download_button("Download CSV", data=csv, file_name="exceptions.csv", mime="text/csv")
