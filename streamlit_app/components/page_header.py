"""Page header — "Welcome back" greeting + title + tagline.

Used at the top of every page (after ``st.set_page_config`` and
``apply_global_styles``). Styled by ``.page-header`` rules in
:mod:`streamlit_app.lib.styles`.
"""

from __future__ import annotations

import html

import streamlit as st


def render(title: str, subtitle: str, *, planner_name: str = "planner") -> None:
    st.markdown(
        f'<div class="page-header">'
        f'  <div class="page-header-greeting">Welcome back, {html.escape(planner_name)} 👋</div>'
        f'  <div class="page-header-title">{html.escape(title)}</div>'
        f'  <div class="page-header-subtitle">{html.escape(subtitle)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
