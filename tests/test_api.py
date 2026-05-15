"""FastAPI surface smoke tests via TestClient.

A session-scoped fixture trains a tiny bundle (the same one the round-trip
test uses) so the API tests have something to load.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = (REPO_ROOT / "data" / "train.csv").exists()

pytestmark = pytest.mark.skipif(not HAS_DATA, reason="Kaggle CSVs not present")


@pytest.fixture(scope="module")
def tiny_bundle_dir(test_cfg, tmp_path_factory):
    from forecastops.training.cv import run_cv
    from forecastops.training.weights import tune_ensemble_weights
    from forecastops.training.retrain import train_full

    bundle_dir = tmp_path_factory.mktemp("bundle")
    cv = run_cv(test_cfg)
    weights, _ = tune_ensemble_weights(cv, step=test_cfg.ensemble.weight_grid_step)
    bundle = train_full(test_cfg, cv, weights)
    bundle.save(bundle_dir)
    return bundle_dir


@pytest.fixture(scope="module")
def client(tiny_bundle_dir):
    from forecastops.api.app import create_app
    app = create_app(bundle_dir=tiny_bundle_dir, data_dir="data")
    with TestClient(app) as c:
        yield c


def test_healthz(client, tiny_bundle_dir):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["bundle"] == str(tiny_bundle_dir)
    assert "forecastops_version" in body


def test_forecast(client):
    r = client.get("/forecast", params={"store_nbr": 1, "family": "GROCERY I"})
    assert r.status_code == 200
    body = r.json()
    assert body["store_nbr"] == 1
    assert body["family"] == "GROCERY I"
    assert body["horizon_days"] == 16
    assert all(p["sales"] >= 0 for p in body["forecast"])


def test_replenish_with_synthetic_inventory(client):
    r = client.post("/replenish", json={"inventory": None})
    assert r.status_code == 200
    rows = r.json()["rows"]
    assert len(rows) == 1782
    valid_codes = {"order", "sufficient_stock", "structural_zero"}
    assert all(row["reason_code"] in valid_codes for row in rows)


def test_scenario_uplift_scales_baseline(client):
    body = {
        "name": "uplift_test",
        "promo_intensity": 1.0, "demand_uplift": 1.5,
        "holiday_sensitivity": 1.0, "oil_stress": 1.0,
    }
    r = client.post("/scenario", json=body)
    assert r.status_code == 200
    body = r.json()
    # Pure post-hoc multiplier path: scenario_total ≈ 1.5 × baseline_total
    assert body["summary"]["scenario_total"] == pytest.approx(
        body["summary"]["baseline_total"] * 1.5, rel=1e-5
    )
    assert body["summary"]["delta_pct"] == pytest.approx(50.0, rel=1e-3)


def test_healthz_exposes_cv_rmsle(client):
    """Bundle was saved without cv_rmsle in this fixture (tune_ensemble_weights
    returns the score, but the fixture calls bundle.save without forwarding it)
    so the field is None and the schema still validates."""
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert "cv_rmsle" in body
    # bundle saved without cv_rmsle in fixture → None
    assert body["cv_rmsle"] is None


def test_scenario_returns_dates(client):
    r = client.post("/scenario", json={
        "name": "dates_test",
        "promo_intensity": 1.0, "demand_uplift": 1.0,
        "holiday_sensitivity": 1.0, "oil_stress": 1.0,
    })
    assert r.status_code == 200
    body = r.json()
    assert "dates" in body
    assert len(body["dates"]) == len(body["daily_baseline"]) == len(body["daily_scenario"])
    # ISO-formatted YYYY-MM-DD strings, sorted ascending
    assert all(len(d) == 10 and d[4] == "-" and d[7] == "-" for d in body["dates"])
    assert body["dates"] == sorted(body["dates"])


def test_pairs_endpoint(client):
    r = client.get("/pairs")
    assert r.status_code == 200
    pairs = r.json()["pairs"]
    # 54 stores × 33 families
    assert len(pairs) == 54 * 33
    assert {"store_nbr", "family"} <= set(pairs[0].keys())
    # Sorted by (store_nbr, family)
    keys = [(p["store_nbr"], p["family"]) for p in pairs]
    assert keys == sorted(keys)
