"""Streamlit ↔ Plotly glue.

``show(fig)`` is a thin wrapper around ``st.plotly_chart`` that pins the
two settings every chart on this dashboard wants: container-width fit and
no modebar. Use it instead of calling ``st.plotly_chart`` directly so the
visual treatment stays consistent.
"""

from __future__ import annotations

import streamlit as st


_PLOTLY_CONFIG = {
    "displayModeBar": False,
    "displaylogo": False,
    "responsive": True,
}


def show(fig, *, key: str | None = None) -> None:
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG, key=key)
