"""KPI card with optional inline SVG sparkline.

Styled by ``.kpi-card`` rules in :mod:`streamlit_app.lib.styles`. The card
uses a CSS grid: left column = label + value + delta pill, right column =
sparkline (or empty when ``spark_values`` is None).
"""

from __future__ import annotations

import html
from typing import Literal

import streamlit as st

from streamlit_app.components import sparkline
from streamlit_app.lib.theme import COLORS


def render(
    label: str,
    value: str,
    *,
    delta: str | None = None,
    delta_direction: Literal["up", "down", "neutral"] = "neutral",
    icon: str | None = None,
    help: str | None = None,
    spark_values: list[float] | None = None,
    spark_color: str | None = None,
) -> None:
    arrow_map = {"up": "↗", "down": "↘", "neutral": ""}
    arrow = arrow_map[delta_direction]

    icon_html = (
        f'<span class="kpi-icon">{html.escape(icon)}</span>' if icon else ""
    )
    delta_html = ""
    if delta is not None:
        delta_html = (
            f'<div class="kpi-delta kpi-delta--{delta_direction}">'
            f"{arrow} {html.escape(delta)}"
            f"</div>"
        )

    spark_html = ""
    if spark_values:
        color = spark_color or COLORS["accent"]
        spark_html = sparkline.svg(spark_values, color=color)

    title_attr = f' title="{html.escape(help)}"' if help else ""

    st.markdown(
        f'<div class="kpi-card"{title_attr}>'
        f'  <div class="kpi-card-body">'
        f'    <div class="kpi-head">{icon_html}<span class="kpi-label">{html.escape(label)}</span></div>'
        f'    <div class="kpi-value">{html.escape(value)}</div>'
        f"    {delta_html}"
        f"  </div>"
        f"  {spark_html}"
        f"</div>",
        unsafe_allow_html=True,
    )
