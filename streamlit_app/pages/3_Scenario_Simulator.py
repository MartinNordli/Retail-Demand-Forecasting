"""Scenario Simulator with YAML preset support.

The scenario form lives in the right action panel (moved from the Streamlit
sidebar to match the SaaS layout's "stake-style" action panel).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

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
from streamlit_app.lib.formatting import fmt_int, fmt_pct
from streamlit_app.lib.styles import apply_global_styles


PRESETS_DIR = Path(__file__).resolve().parents[2] / "configs" / "scenarios"
PRESET_NAMES = ["custom", "black_friday", "easter_week", "oil_shock"]


def _load_preset(name: str) -> dict:
    if name == "custom":
        return {}
    p = PRESETS_DIR / f"{name}.yaml"
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


st.set_page_config(page_title="Scenario Simulator", layout="wide")
apply_global_styles()
sidebar_brand.render()


page_header.render(
    title="Scenario Simulator",
    subtitle="Probe the model with what-if knobs: promo, demand uplift, holiday sensitivity, oil stress.",
)


main_col, panel_col = st.columns([2, 1], gap="large")

with panel_col:
    with right_panel.open(
        eyebrow="Scenario",
        title="What-if knobs",
        subtitle="Choose a preset or tune sliders, then run the scenario.",
    ):
        preset = st.selectbox("Preset", PRESET_NAMES, index=0, key="scen_preset")
        seeded = _load_preset(preset)

        with st.form("scenario_form"):
            name = st.text_input("Name", value=seeded.get("name", preset))
            promo_intensity = st.slider(
                "Promo intensity", 0.0, 3.0,
                float(seeded.get("promo_intensity", 1.0)), step=0.1,
            )
            demand_uplift = st.slider(
                "Demand uplift", 0.5, 2.0,
                float(seeded.get("demand_uplift", 1.0)), step=0.05,
            )
            holiday_sensitivity = st.slider(
                "Holiday sensitivity", 0.0, 2.0,
                float(seeded.get("holiday_sensitivity", 1.0)), step=0.05,
            )
            oil_stress = st.slider(
                "Oil stress", 0.0, 2.0,
                float(seeded.get("oil_stress", 1.0)), step=0.05,
            )
            submitted = st.form_submit_button("Run scenario")


if not submitted:
    with main_col:
        st.info("Tune the knobs in the right panel and click **Run scenario**.")
    st.stop()


with st.spinner("Computing scenario (re-inference may take ~2s)…"):
    try:
        response = api_client.post_scenario(
            name=name,
            promo_intensity=promo_intensity,
            demand_uplift=demand_uplift,
            holiday_sensitivity=holiday_sensitivity,
            oil_stress=oil_stress,
        )
    except api_client.APIUnavailable as e:
        error_banner.render(e)


summary = response["summary"]
delta_pct = summary["delta_pct"]
delta_dir = "up" if delta_pct > 0 else ("down" if delta_pct < 0 else "neutral")

with main_col:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card.render("Baseline total", fmt_int(summary["baseline_total"]),
                        icon="▦",
                        spark_values=response["daily_baseline"],
                        delta_direction="neutral")
    with c2:
        kpi_card.render("Scenario total", fmt_int(summary["scenario_total"]),
                        icon="▣",
                        spark_values=response["daily_scenario"],
                        delta_direction=delta_dir)
    with c3:
        kpi_card.render("Δ", fmt_pct(delta_pct), icon="Δ",
                        delta="vs baseline",
                        delta_direction=delta_dir)
    with c4:
        max_day = max(zip(response["dates"], response["daily_scenario"]),
                      key=lambda t: t[1], default=("—", 0))
        kpi_card.render("Peak day (scenario)", max_day[0], icon="🔺",
                        delta=fmt_int(max_day[1]),
                        delta_direction="up")

    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;padding:14px 18px 0 18px;">'
            f'<div style="font-size:16px;font-weight:600;color:var(--text);">Baseline vs scenario — \'{response["name"]}\'</div>'
            f'<div style="font-size:12px;color:var(--text-dim);">Predicted units sold per day · {fmt_pct(delta_pct)} total</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        fig = forecast_chart.baseline_vs_scenario(
            dates=response["dates"],
            daily_baseline=response["daily_baseline"],
            daily_scenario=response["daily_scenario"],
            title="",
        )
        charts.show(fig)


# ----- Bottom tabs: daily breakdown + knobs -----
daily_df = pd.DataFrame({
    "date": response["dates"],
    "baseline": response["daily_baseline"],
    "scenario": response["daily_scenario"],
})
daily_df["delta"] = daily_df["scenario"] - daily_df["baseline"]
daily_df["delta_pct"] = (daily_df["delta"] / daily_df["baseline"] * 100).round(2)

knobs_df = pd.DataFrame([{
    "name": name,
    "promo_intensity": promo_intensity,
    "demand_uplift": demand_uplift,
    "holiday_sensitivity": holiday_sensitivity,
    "oil_stress": oil_stress,
}])

st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)
bottom_tabs.render(
    {
        "Daily": daily_df,
        "Knobs used": knobs_df,
    },
    download_name=f"scenario_{name}",
)
