"""Visual design tokens + Plotly template for the demand-planner dashboard.

Importing this module registers ``forecastops_light`` as the default Plotly
template, so any subsequent ``plotly.express`` or ``plotly.graph_objects``
figure inherits the right fonts, gridlines, and orange colorway.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio


COLORS = {
    "bg":          "#F4F5F7",
    "surface":     "#FFFFFF",
    "surface_alt": "#FAFAFC",
    "border":      "#E5E7EB",
    "text":        "#1A1D26",
    "text_dim":    "#8A8F99",
    "accent":      "#F45B36",
    "accent_dim":  "rgba(244, 91, 54, 0.10)",
    "success":     "#22C55E",
    "warn":        "#EF4444",
    "info":        "#3B82F6",
}

FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

CHART_HEIGHT_SM = 320
CHART_HEIGHT_MD = 400
CHART_HEIGHT_LG = 480

# Faint horizontal grid — 8% opacity of the text dim color
_GRID = "rgba(138, 143, 153, 0.18)"
_TICK = "rgba(26, 29, 38, 0.55)"

_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT_STACK, color=COLORS["text"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[
            COLORS["accent"], COLORS["info"], COLORS["success"],
            COLORS["warn"], "#A78BFA", "#F59E0B",
        ],
        xaxis=dict(
            gridcolor="rgba(0,0,0,0)", zeroline=False, showline=False,
            ticks="", mirror=False,
            showspikes=True, spikecolor=COLORS["accent"], spikethickness=1,
            spikedash="dot", spikemode="across",
            tickfont=dict(color=_TICK, size=11),
        ),
        yaxis=dict(
            gridcolor=_GRID, zeroline=False, showline=False,
            ticks="", mirror=False,
            tickfont=dict(color=_TICK, size=11),
        ),
        margin=dict(l=20, r=20, t=40, b=24),
        legend=dict(
            bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)",
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1.0,
            font=dict(color=COLORS["text_dim"], size=11),
        ),
        hoverlabel=dict(bgcolor=COLORS["surface"], bordercolor=COLORS["border"]),
    )
)

pio.templates["forecastops_light"] = _TEMPLATE
pio.templates.default = "forecastops_light"
