"""Tabbed bottom table — multiple DataFrames behind tab labels.

Used at the bottom of every page to surface a structured view of the
page's primary data (replenishment plan, exceptions queue, …).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render(
    tab_data: dict[str, pd.DataFrame],
    *,
    columns: list[str] | None = None,
    download_name: str | None = None,
) -> None:
    """Render a `st.tabs` strip; each tab gets its own DataFrame.

    Parameters
    ----------
    tab_data
        Mapping of tab label → DataFrame. Order of the dict drives tab order.
    columns
        If supplied, restrict each DataFrame to these columns (silently
        skips columns that don't exist in a given frame).
    download_name
        If supplied, render a download button per tab with this stem.
    """
    if not tab_data:
        return

    labels = list(tab_data.keys())
    tabs = st.tabs(labels)
    for tab, label in zip(tabs, labels):
        df = tab_data[label]
        with tab:
            if columns is not None:
                shown = [c for c in columns if c in df.columns]
                view = df[shown] if shown else df
            else:
                view = df
            st.dataframe(view, use_container_width=True, hide_index=True)
            if download_name is not None and not df.empty:
                csv = view.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download CSV",
                    data=csv,
                    file_name=f"{download_name}_{label.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    key=f"dl_{download_name}_{label}",
                )
