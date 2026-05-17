"""Plotly figures reused by Home and the Forecast/Scenario pages.

All figures inherit the ``forecastops_light`` template registered by
:mod:`streamlit_app.lib.theme`. Lines use ``shape='spline'`` for a smooth
monotone-curve look; area fills use ``fillgradient`` so the accent fades
from saturated at the top to fully transparent at the baseline.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from streamlit_app.lib.theme import (
    CHART_HEIGHT_MD,
    CHART_HEIGHT_SM,
    COLORS,
)


# Accent (orange) at 25% at the top → fully transparent at the baseline.
_ACCENT_GRADIENT = dict(
    type="vertical",
    colorscale=[
        (0.0, "rgba(244, 91, 54, 0)"),
        (1.0, "rgba(244, 91, 54, 0.25)"),
    ],
)


def daily_total(dates: list[str], values: list[float], *, title: str) -> go.Figure:
    """Smooth accent curve with a vertical gradient fill — Home dashboard."""
    df = pd.DataFrame({"date": pd.to_datetime(dates), "sales": values})
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["sales"], mode="lines",
        line=dict(color=COLORS["accent"], width=2.5, shape="spline", smoothing=1.0),
        fill="tozeroy",
        fillgradient=_ACCENT_GRADIENT,
        name="Daily total",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f} units<extra></extra>",
    ))
    fig.update_layout(
        title=title, height=CHART_HEIGHT_SM,
        yaxis_title="Units sold (forecast)",
        xaxis_title=None,
    )
    return fig


def forecast_curve(forecast_points: list[dict], *, title: str) -> go.Figure:
    """Per-pair forecast + 7-day rolling overlay — Forecast Explorer."""
    df = pd.DataFrame(forecast_points)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["rolling_7d"] = df["sales"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["sales"], mode="lines",
        line=dict(color=COLORS["accent"], width=2.5, shape="spline", smoothing=1.0),
        fill="tozeroy",
        fillgradient=_ACCENT_GRADIENT,
        name="Forecast",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.1f} units<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rolling_7d"], mode="lines",
        line=dict(color="rgba(59, 130, 246, 0.65)", width=1.6, shape="spline"),
        name="7-day rolling",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.1f} units<extra></extra>",
    ))
    fig.update_layout(
        title=title, height=CHART_HEIGHT_MD,
        yaxis_title="Units sold (forecast)",
        xaxis_title=None,
    )
    return fig


def baseline_vs_scenario(
    dates: list[str],
    daily_baseline: list[float],
    daily_scenario: list[float],
    *,
    title: str,
) -> go.Figure:
    """Two-curve overlay — Scenario Simulator. Baseline is muted blue;
    scenario is the accent so the *delta* reads at a glance."""
    x = pd.to_datetime(dates)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=daily_baseline, mode="lines",
        line=dict(color="rgba(59, 130, 246, 0.65)", width=1.6, shape="spline"),
        name="Baseline",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f} units<extra>baseline</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=daily_scenario, mode="lines",
        line=dict(color=COLORS["accent"], width=2.5, shape="spline", smoothing=1.0),
        fill="tonexty",
        fillgradient=_ACCENT_GRADIENT,
        name="Scenario",
        hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f} units<extra>scenario</extra>",
    ))
    fig.update_layout(
        title=title, height=CHART_HEIGHT_MD,
        yaxis_title="Units sold (forecast)",
        xaxis_title=None,
    )
    return fig
