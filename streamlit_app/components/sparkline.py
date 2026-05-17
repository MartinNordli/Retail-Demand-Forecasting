"""Inline SVG sparkline generator for KPI cards.

Returns a string containing a self-contained ``<svg>`` element. Used by
:mod:`streamlit_app.components.kpi_card` so the line sits visually inside
the same HTML card as the rest of the KPI content (Streamlit can't host a
Plotly chart inside a markdown block).
"""

from __future__ import annotations


def svg(
    values: list[float],
    *,
    width: int = 88,
    height: int = 36,
    color: str = "#F45B36",
    fill: bool = True,
) -> str:
    """Render a thin spline-like sparkline. Returns "" for empty input."""
    if not values or len(values) < 2:
        return ""

    mn = min(values)
    mx = max(values)
    rng = (mx - mn) or 1.0
    top_pad = height * 0.10
    bot_pad = height * 0.10
    usable = height - top_pad - bot_pad

    pts: list[tuple[float, float]] = []
    n = len(values)
    for i, v in enumerate(values):
        x = i * width / (n - 1)
        y = (height - bot_pad) - (v - mn) / rng * usable
        pts.append((x, y))

    line_d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

    fill_layer = ""
    if fill:
        area_pts = (
            f"{pts[0][0]:.1f},{height:.1f} "
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            + f" {pts[-1][0]:.1f},{height:.1f}"
        )
        fill_layer = (
            f'<polygon points="{area_pts}" fill="{color}" fill-opacity="0.14"/>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" class="kpi-spark" '
        f'preserveAspectRatio="none" width="{width}" height="{height}">'
        f"{fill_layer}"
        f'<polyline points="{line_d}" fill="none" stroke="{color}" '
        f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
        f"</svg>"
    )
