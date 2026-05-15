"""CSV upload widget for a custom inventory snapshot.

Returns a hashable `tuple` of row-dicts so the result can be passed straight
into `api_client.post_replenish` / `post_exceptions` (both are
`st.cache_data`-decorated).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st


REQUIRED_COLS = {"store_nbr", "family", "on_hand", "on_order"}


def render(key: str) -> tuple | None:
    upload = st.file_uploader(
        "Inventory CSV (optional)",
        type="csv",
        key=f"{key}_uploader",
        help="Columns: store_nbr, family, on_hand, on_order, lead_time_days?, service_level?. "
             "If omitted, the API synthesises a default snapshot from training history.",
    )
    if upload is None:
        return None

    try:
        df = pd.read_csv(upload)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        return None

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        st.error(f"Missing required columns: {sorted(missing)}")
        return None

    st.caption(f"{len(df)} rows — preview:")
    st.dataframe(df.head(), use_container_width=True)
    return tuple(df.to_dict(orient="records"))
