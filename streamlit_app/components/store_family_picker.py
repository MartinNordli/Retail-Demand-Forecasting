"""Two-selectbox store/family picker backed by `GET /pairs`."""

from __future__ import annotations

import streamlit as st

from streamlit_app.components import error_banner
from streamlit_app.lib.api_client import APIUnavailable, list_pairs


def render(key_prefix: str) -> tuple[int, str]:
    try:
        pairs = list_pairs()["pairs"]
    except APIUnavailable as e:
        error_banner.render(e)
        return  # unreachable — error_banner calls st.stop()

    stores = sorted({p["store_nbr"] for p in pairs})
    by_store: dict[int, list[str]] = {}
    for p in pairs:
        by_store.setdefault(p["store_nbr"], []).append(p["family"])
    for s in by_store:
        by_store[s].sort()

    store = st.selectbox("Store", stores, key=f"{key_prefix}_store")
    family = st.selectbox("Family", by_store[store], key=f"{key_prefix}_family")
    return int(store), str(family)
