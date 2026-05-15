"""What-if scenario simulator with YAML preset support."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import yaml

from streamlit_app.components import error_banner, forecast_chart
from streamlit_app.lib import api_client
from streamlit_app.lib.formatting import fmt_int, fmt_pct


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
st.title("Scenario Simulator")
st.caption("Run a what-if forecast against the saved bundle.")


with st.sidebar:
    st.header("Scenario")
    preset = st.selectbox("Preset", PRESET_NAMES, index=0)
    seeded = _load_preset(preset)

    with st.form("scenario_form"):
        name = st.text_input("Name", value=seeded.get("name", preset))
        promo_intensity = st.slider(
            "Promo intensity", 0.0, 3.0,
            float(seeded.get("promo_intensity", 1.0)), step=0.1,
            help="Multiplier on every promo-related feature. Re-runs inference.",
        )
        demand_uplift = st.slider(
            "Demand uplift", 0.5, 2.0,
            float(seeded.get("demand_uplift", 1.0)), step=0.05,
            help="Post-hoc multiplier on the predicted demand.",
        )
        holiday_sensitivity = st.slider(
            "Holiday sensitivity", 0.0, 2.0,
            float(seeded.get("holiday_sensitivity", 1.0)), step=0.05,
            help="Multiplier applied only on holiday rows.",
        )
        oil_stress = st.slider(
            "Oil stress", 0.0, 2.0,
            float(seeded.get("oil_stress", 1.0)), step=0.05,
            help="Multiplier on oil-price features. Re-runs inference.",
        )
        submitted = st.form_submit_button("Run scenario")


if not submitted:
    st.info("Tune the knobs in the sidebar and click **Run scenario**.")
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
c1, c2, c3 = st.columns(3)
c1.metric("Baseline total", fmt_int(summary["baseline_total"]))
c2.metric("Scenario total", fmt_int(summary["scenario_total"]))
c3.metric("Δ", fmt_pct(summary["delta_pct"]))


fig = forecast_chart.baseline_vs_scenario(
    dates=response["dates"],
    daily_baseline=response["daily_baseline"],
    daily_scenario=response["daily_scenario"],
    title=f"Baseline vs scenario — '{response['name']}'",
)
st.plotly_chart(fig, use_container_width=True)


with st.expander("Knobs used"):
    st.json({
        "name": name,
        "promo_intensity": promo_intensity,
        "demand_uplift": demand_uplift,
        "holiday_sensitivity": holiday_sensitivity,
        "oil_stress": oil_stress,
    })
