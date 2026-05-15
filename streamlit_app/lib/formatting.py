"""Number and date formatters used across pages."""

from __future__ import annotations


def fmt_int(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{int(round(float(value))):,}".replace(",", " ")


def fmt_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):,.{decimals}f}".replace(",", " ")


def fmt_pct(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):+.{decimals}f}%"


def fmt_rmsle(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"
