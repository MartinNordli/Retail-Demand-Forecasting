"""Render a planner-friendly screen when the API is unreachable."""

from __future__ import annotations

import streamlit as st

from streamlit_app.lib.api_client import APIUnavailable


def render(exc: APIUnavailable) -> None:
    st.error(
        f"**Cannot reach the forecastops API at `{exc.url}`.**\n\n"
        f"Start it in another terminal:\n\n"
        f"```\nforecastops serve --model-dir models/v2\n```\n\n"
        f"Override the URL with `FORECASTOPS_API_URL`.\n\n"
        f"_Detail:_ {exc.detail}"
    )
    st.stop()
