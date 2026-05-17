"""Right-side action / details panel.

Provides a context-manager-style opener so pages can host *interactive*
Streamlit widgets (sliders, buttons) inside the white card visually
defined by ``.right-panel`` in :mod:`streamlit_app.lib.styles`.

Usage::

    with right_panel.open(eyebrow="Next priority", title="Store 1 · GROCERY I"):
        st.markdown("...stats...")
        st.button("View plan")
"""

from __future__ import annotations

import html
from contextlib import contextmanager
from typing import Iterator

import streamlit as st


@contextmanager
def open(
    *,
    eyebrow: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
) -> Iterator[None]:
    header_parts = []
    if eyebrow:
        header_parts.append(
            f'<div class="right-panel-eyebrow">{html.escape(eyebrow)}</div>'
        )
    if title:
        header_parts.append(
            f'<div class="right-panel-title">{html.escape(title)}</div>'
        )
    if subtitle:
        header_parts.append(
            f'<div class="right-panel-subtitle">{html.escape(subtitle)}</div>'
        )
    header_html = "".join(header_parts)

    st.markdown(
        f'<div class="right-panel">{header_html}', unsafe_allow_html=True
    )
    try:
        yield
    finally:
        st.markdown("</div>", unsafe_allow_html=True)


def stat(label: str, value: str) -> None:
    """A single label-value row inside the panel."""
    st.markdown(
        f'<div class="right-panel-stat">'
        f'  <span class="right-panel-stat-label">{html.escape(label)}</span>'
        f'  <span class="right-panel-stat-value">{html.escape(value)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def divider() -> None:
    st.markdown('<div class="right-panel-divider"></div>', unsafe_allow_html=True)


def cta(label: str, value: str) -> None:
    """The big orange "to receive" / "you'll get" output before the action button."""
    st.markdown(
        f'<div class="right-panel-cta">{html.escape(label)}</div>'
        f'<div class="right-panel-cta-value">{html.escape(value)}</div>',
        unsafe_allow_html=True,
    )
