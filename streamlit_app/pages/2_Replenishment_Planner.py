"""Recommended orders with adjustable lead time, service level, and optional
inventory upload."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from streamlit_app.components import error_banner, inventory_uploader
from streamlit_app.lib import api_client
from streamlit_app.lib.formatting import fmt_int


st.set_page_config(page_title="Replenishment Planner", layout="wide")
st.title("Replenishment Planner")
st.caption("Per-(store, family) order quantities — standard inventory equation.")


with st.sidebar:
    st.header("Controls")
    lead_time_days = st.slider("Lead time (days)", 1, 14, 3)
    service_level = st.slider("Service level", 0.80, 0.99, 0.95, step=0.01)
    inventory = inventory_uploader.render("repl")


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

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pairs to order", fmt_int(counts.get("order", 0)))
c2.metric("Sufficient stock", fmt_int(counts.get("sufficient_stock", 0)))
c3.metric("Structural zero", fmt_int(counts.get("structural_zero", 0)))
c4.metric("Total recommended", fmt_int(df["recommended_order"].sum()))


tab1, tab2 = st.tabs(["Distribution", "Top 20 orders"])

with tab1:
    cov_df = df[df["days_of_cover_after_order"] < 60].copy()
    fig = px.histogram(
        cov_df, x="days_of_cover_after_order", color="reason_code",
        nbins=40, title="Days of cover after order (capped at 60)",
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    top = df[df["reason_code"] == "order"].nlargest(20, "recommended_order").copy()
    top["pair"] = top["store_nbr"].astype(str) + " · " + top["family"]
    fig = px.bar(
        top, x="recommended_order", y="pair", orientation="h",
        title="Top 20 recommended orders",
    )
    fig.update_layout(yaxis=dict(autorange="reversed"), height=600)
    st.plotly_chart(fig, use_container_width=True)


st.subheader("Full order plan")
st.dataframe(df, use_container_width=True, hide_index=True)

csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download CSV",
    data=csv,
    file_name="orders.csv",
    mime="text/csv",
)
