"""Sidebar branding block — logo + product name + a "Home" section label.

Styled by ``.sidebar-brand*`` rules in :mod:`streamlit_app.lib.styles`. The
multipage nav that Streamlit auto-renders below this block picks up the
section-divider visual cue.
"""

from __future__ import annotations

import streamlit as st


def render(section: str = "Navigation") -> None:
    st.sidebar.markdown(
        '<div class="sidebar-brand">'
        '  <div class="sidebar-brand-logo">⬢</div>'
        '  <div class="sidebar-brand-name">ForecastOps</div>'
        '</div>'
        f'<div class="sidebar-section">{section}</div>',
        unsafe_allow_html=True,
    )
