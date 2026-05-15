"""Thin wrapper around st.metric so KPI styling stays consistent."""

from __future__ import annotations

import streamlit as st


def render(label: str, value: str, *, delta: str | None = None, help: str | None = None) -> None:
    st.metric(label=label, value=value, delta=delta, help=help)
