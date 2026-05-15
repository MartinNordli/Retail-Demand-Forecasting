"""Plotly figures reused by Home and the Forecast/Scenario pages."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def daily_total(dates: list[str], values: list[float], *, title: str) -> go.Figure:
    df = pd.DataFrame({"date": pd.to_datetime(dates), "sales": values})
    fig = px.line(df, x="date", y="sales", markers=True, title=title)
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def forecast_curve(forecast_points: list[dict], *, title: str) -> go.Figure:
    df = pd.DataFrame(forecast_points)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["rolling_7d"] = df["sales"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["sales"], mode="lines+markers", name="Forecast",
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["rolling_7d"], mode="lines",
        name="7-day rolling", line=dict(dash="dot"),
    ))
    fig.update_layout(title=title, height=400, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def baseline_vs_scenario(
    dates: list[str],
    daily_baseline: list[float],
    daily_scenario: list[float],
    *,
    title: str,
) -> go.Figure:
    x = pd.to_datetime(dates)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=daily_baseline, mode="lines+markers", name="Baseline"))
    fig.add_trace(go.Scatter(x=x, y=daily_scenario, mode="lines+markers", name="Scenario"))
    fig.update_layout(title=title, height=400, margin=dict(l=20, r=20, t=50, b=20))
    return fig
