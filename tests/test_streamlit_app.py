"""Smoke tests for the Phase 4 Streamlit pages.

Each test patches ``streamlit_app.lib.api_client`` with deterministic fakes so
the pages render without contacting a live API. Uses
``streamlit.testing.v1.AppTest`` (requires Streamlit ≥ 1.32).

The dashboard renders KPIs as HTML cards (``<div class="kpi-card">``) and
the right action panel as ``<div class="right-panel">``; assertions inspect
``at.get("markdown")`` bodies for those markers and label strings.
"""

from __future__ import annotations

from pathlib import Path

import pytest


pytest.importorskip("streamlit", minversion="1.32")
from streamlit.testing.v1 import AppTest  # noqa: E402

from streamlit_app.lib import api_client  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "streamlit_app"


# ---------- fakes -------------------------------------------------------------

_FAKE_PAIRS = {"pairs": [
    {"store_nbr": s, "family": f}
    for s in [1, 2]
    for f in ["GROCERY I", "BEVERAGES"]
]}

_FAKE_HEALTH = {
    "status": "ok",
    "bundle": "/fake/bundle",
    "trained_at": "2026-05-01T12:00:00+00:00",
    "forecastops_version": "0.3.0",
    "cv_rmsle": 0.3920,
}

_FAKE_FORECAST = {
    "store_nbr": 1, "family": "GROCERY I", "horizon_days": 3,
    "forecast": [
        {"date": "2017-08-16", "sales": 100.0},
        {"date": "2017-08-17", "sales": 110.0},
        {"date": "2017-08-18", "sales": 95.0},
    ],
}

_FAKE_REPLENISH = {"rows": [
    {"store_nbr": 1, "family": "GROCERY I",
     "recommended_order": 50.0, "forecast_lead_time_demand": 300.0,
     "safety_stock": 20.0, "on_hand": 270.0, "on_order": 0.0,
     "days_of_cover_after_order": 8.5, "lead_time_days": 3,
     "service_level": 0.95, "demand_std": 12.0, "reason_code": "order"},
    {"store_nbr": 1, "family": "BEVERAGES",
     "recommended_order": 0.0, "forecast_lead_time_demand": 50.0,
     "safety_stock": 5.0, "on_hand": 100.0, "on_order": 0.0,
     "days_of_cover_after_order": 21.0, "lead_time_days": 3,
     "service_level": 0.95, "demand_std": 3.0, "reason_code": "sufficient_stock"},
    {"store_nbr": 2, "family": "GROCERY I",
     "recommended_order": 0.0, "forecast_lead_time_demand": 0.0,
     "safety_stock": 0.0, "on_hand": 0.0, "on_order": 0.0,
     "days_of_cover_after_order": 0.0, "lead_time_days": 3,
     "service_level": 0.95, "demand_std": 0.0, "reason_code": "structural_zero"},
]}

_FAKE_SCENARIO = {
    "name": "test",
    "summary": {"baseline_total": 1000.0, "scenario_total": 1500.0, "delta_pct": 50.0},
    "dates": ["2017-08-16", "2017-08-17", "2017-08-18"],
    "daily_baseline": [300.0, 400.0, 300.0],
    "daily_scenario": [450.0, 600.0, 450.0],
}

_FAKE_EXCEPTIONS = {"rows": [
    {"store_nbr": 1, "family": "GROCERY I", "priority": 0.82,
     "score_volume": 0.9, "score_uncertainty": 0.5,
     "score_wow_change": 0.3, "score_stockout_risk": 0.95,
     "total_forecast": 1500.0, "on_hand": 270.0, "on_order": 0.0,
     "demand_std": 12.0, "top_reason": "stockout_risk"},
    {"store_nbr": 2, "family": "BEVERAGES", "priority": 0.55,
     "score_volume": 0.7, "score_uncertainty": 0.4,
     "score_wow_change": 0.6, "score_stockout_risk": 0.5,
     "total_forecast": 800.0, "on_hand": 50.0, "on_order": 20.0,
     "demand_std": 8.0, "top_reason": "volume"},
]}


@pytest.fixture
def fake_api(monkeypatch):
    """Patch every api_client function to return canned payloads."""
    monkeypatch.setattr(api_client, "get_health", lambda: _FAKE_HEALTH)
    monkeypatch.setattr(api_client, "list_pairs", lambda: _FAKE_PAIRS)
    monkeypatch.setattr(api_client, "get_forecast",
                        lambda store_nbr, family: _FAKE_FORECAST)
    monkeypatch.setattr(api_client, "post_replenish",
                        lambda inventory, lead_time_days, service_level: _FAKE_REPLENISH)
    monkeypatch.setattr(api_client, "post_scenario",
                        lambda name, promo_intensity, demand_uplift,
                               holiday_sensitivity, oil_stress,
                               service_level=None: _FAKE_SCENARIO)
    monkeypatch.setattr(api_client, "post_exceptions",
                        lambda inventory, top, weight_volume, weight_uncertainty,
                               weight_wow_change, weight_stockout_risk: _FAKE_EXCEPTIONS)
    return monkeypatch


def _run(page: str) -> AppTest:
    at = AppTest.from_file(str(APP_DIR / page), default_timeout=30)
    at.run()
    return at


def _markdown_bodies(at: AppTest) -> str:
    return "\n".join(m.value for m in at.get("markdown"))


# ---------- Home --------------------------------------------------------------

def test_home_renders(fake_api):
    at = _run("Home.py")
    assert not at.exception
    md = _markdown_bodies(at)
    assert "Total 15-day forecast" in md
    assert "Last-run accuracy" in md
    assert "Open recommendations" in md
    assert "Top risk score" in md


def test_home_handles_api_down(monkeypatch):
    def boom():
        raise api_client.APIUnavailable("http://127.0.0.1:8000", "connection refused")
    monkeypatch.setattr(api_client, "get_health", boom)
    at = _run("Home.py")
    assert len(at.error) >= 1
    assert "127.0.0.1:8000" in at.error[0].value


def test_home_has_right_panel(fake_api):
    at = _run("Home.py")
    md = _markdown_bodies(at)
    assert "right-panel" in md
    assert "Next priority" in md


def test_home_has_bottom_tabs(fake_api):
    at = _run("Home.py")
    # Each st.tabs() entry surfaces as a Tab element with a .label attribute.
    labels = [t.label for t in at.get("tab")]
    assert "Orders" in labels
    assert "Sufficient stock" in labels
    assert "Structural zero" in labels


def test_global_styles_inject(fake_api):
    at = _run("Home.py")
    md = _markdown_bodies(at)
    assert ".kpi-card" in md
    assert ".right-panel" in md
    assert ".page-header" in md


def test_page_header_renders(fake_api):
    at = _run("Home.py")
    md = _markdown_bodies(at)
    assert "Welcome back" in md
    assert "Demand planning" in md


# ---------- Forecast Explorer -------------------------------------------------

def test_forecast_explorer_renders(fake_api):
    at = _run("pages/1_Forecast_Explorer.py")
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 1
    md = _markdown_bodies(at)
    assert "Total (15 d)" in md
    assert "Peak day" in md
    assert "right-panel" in md


# ---------- Replenishment Planner --------------------------------------------

def test_replenish_renders(fake_api):
    at = _run("pages/2_Replenishment_Planner.py")
    assert not at.exception
    assert len(at.dataframe) >= 1
    md = _markdown_bodies(at)
    assert "Pairs to order" in md
    assert "Total recommended" in md
    # Controls moved to right panel
    assert "right-panel" in md


# ---------- Scenario Simulator -----------------------------------------------

def test_scenario_pre_submit_shows_hint(fake_api):
    at = _run("pages/3_Scenario_Simulator.py")
    assert not at.exception
    assert len(at.info) >= 1


def test_scenario_after_submit_shows_metrics(fake_api):
    at = AppTest.from_file(str(APP_DIR / "pages/3_Scenario_Simulator.py"), default_timeout=30)
    at.run()
    assert len(at.button) >= 1
    at.button[0].click().run()
    assert not at.exception
    md = _markdown_bodies(at)
    assert "Baseline total" in md
    assert "Scenario total" in md


def test_scenario_controls_in_right_panel(fake_api):
    at = _run("pages/3_Scenario_Simulator.py")
    md = _markdown_bodies(at)
    # Form lives inside the right-panel block
    assert "right-panel" in md
    assert "What-if knobs" in md


# ---------- Risk & Exceptions ------------------------------------------------

def test_exceptions_renders(fake_api):
    at = _run("pages/4_Risk_and_Exceptions.py")
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert len(at.get("plotly_chart")) >= 1
    md = _markdown_bodies(at)
    assert "Stockout-risk-led" in md
    assert "right-panel" in md
