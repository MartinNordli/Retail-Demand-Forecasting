"""Thin httpx wrapper around the forecastops FastAPI surface.

Pages call these functions; the Streamlit cache (`st.cache_data`) memoises
responses so navigating between pages doesn't re-fetch identical data.

A connection failure surfaces as :class:`APIUnavailable`. Pages catch it and
hand it to :mod:`streamlit_app.components.error_banner` for a planner-friendly
error screen.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st


class APIUnavailable(Exception):
    """Raised when the FastAPI surface cannot be reached or returns non-2xx."""

    def __init__(self, url: str, detail: str) -> None:
        super().__init__(f"{url}: {detail}")
        self.url = url
        self.detail = detail


def base_url() -> str:
    return os.environ.get("FORECASTOPS_API_URL", "http://127.0.0.1:8000")


def _request(method: str, path: str, *, params=None, json=None) -> dict:
    url = base_url()
    try:
        with httpx.Client(base_url=url, timeout=30.0) as client:
            r = client.request(method, path, params=params, json=json)
    except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout) as e:
        raise APIUnavailable(url, f"connection failed: {e}") from e
    if r.status_code >= 400:
        raise APIUnavailable(url, f"{method} {path} → HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


@st.cache_data(ttl=10)
def get_health() -> dict:
    return _request("GET", "/healthz")


@st.cache_data(ttl=300)
def list_pairs() -> dict:
    return _request("GET", "/pairs")


@st.cache_data(ttl=300)
def get_forecast(store_nbr: int, family: str) -> dict:
    return _request("GET", "/forecast", params={"store_nbr": store_nbr, "family": family})


@st.cache_data(ttl=120)
def post_replenish(
    inventory: tuple | None,
    lead_time_days: int | None,
    service_level: float | None,
) -> dict:
    body: dict = {"inventory": list(inventory) if inventory else None}
    if lead_time_days is not None:
        body["lead_time_days"] = int(lead_time_days)
    if service_level is not None:
        body["service_level"] = float(service_level)
    return _request("POST", "/replenish", json=body)


@st.cache_data(ttl=120)
def post_scenario(
    name: str,
    promo_intensity: float,
    demand_uplift: float,
    holiday_sensitivity: float,
    oil_stress: float,
    service_level: float | None = None,
) -> dict:
    body = {
        "name": name,
        "promo_intensity": float(promo_intensity),
        "demand_uplift": float(demand_uplift),
        "holiday_sensitivity": float(holiday_sensitivity),
        "oil_stress": float(oil_stress),
        "service_level": service_level,
    }
    return _request("POST", "/scenario", json=body)


@st.cache_data(ttl=120)
def post_exceptions(
    inventory: tuple | None,
    top: int,
    weight_volume: float,
    weight_uncertainty: float,
    weight_wow_change: float,
    weight_stockout_risk: float,
) -> dict:
    body = {
        "inventory": list(inventory) if inventory else None,
        "top": int(top),
        "weight_volume": float(weight_volume),
        "weight_uncertainty": float(weight_uncertainty),
        "weight_wow_change": float(weight_wow_change),
        "weight_stockout_risk": float(weight_stockout_risk),
    }
    return _request("POST", "/exceptions", json=body)


def clear_all_caches() -> None:
    """Wipe every cached API response (the Refresh button on Home calls this).

    Tolerant of monkeypatched functions that lack the ``.clear`` attribute
    so that test fakes don't have to mimic the ``st.cache_data`` interface.
    """
    for fn in (get_health, list_pairs, get_forecast, post_replenish, post_scenario, post_exceptions):
        clear = getattr(fn, "clear", None)
        if clear is not None:
            clear()
