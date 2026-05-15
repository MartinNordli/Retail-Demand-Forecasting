"""Unit tests for forecastops.business.scenarios.

The full re-inference path requires a trained bundle, which the
``test_artifacts`` test already exercises end-to-end. Here we focus on the
post-hoc multiplier path with a stub bundle so the tests are fast and
deterministic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastops.business.scenarios import Scenario


REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = (REPO_ROOT / "data" / "train.csv").exists()


def test_identity_scenario_is_identity():
    sc = Scenario(name="id")
    assert sc.is_identity()
    sc2 = Scenario(name="x", demand_uplift=1.0001)
    assert not sc2.is_identity()


def test_scenario_from_yaml(tmp_path):
    p = tmp_path / "scn.yaml"
    p.write_text(
        "name: demo\n"
        "promo_intensity: 1.5\n"
        "demand_uplift: 1.2\n"
        "holiday_sensitivity: 1.0\n"
        "oil_stress: 1.0\n"
    )
    sc = Scenario.from_yaml(p)
    assert sc.name == "demo"
    assert sc.promo_intensity == 1.5
    assert sc.demand_uplift == 1.2


@pytest.mark.skipif(not HAS_DATA, reason="Kaggle CSVs not present")
def test_demand_uplift_scales_baseline(test_cfg, tmp_path):
    """``demand_uplift=1.5`` must scale every prediction by exactly 1.5
    when no re-inference path is triggered."""
    from forecastops.business.scenarios import apply_scenario
    from forecastops.training.cv import run_cv
    from forecastops.training.weights import tune_ensemble_weights
    from forecastops.training.retrain import train_full
    from forecastops.business.scenarios import Scenario
    from forecastops.data.loader import load_data_cached
    from forecastops.features.pipeline import preprocess
    from forecastops.inference.predict import predict

    cv = run_cv(test_cfg)
    weights, _ = tune_ensemble_weights(cv, step=test_cfg.ensemble.weight_grid_step)
    bundle = train_full(test_cfg, cv, weights)

    raw = load_data_cached(test_cfg.paths.data_dir)
    _, test_df = preprocess(raw=raw)
    X = test_df.drop(columns=[c for c in ["id", "date", "sales"] if c in test_df.columns])
    baseline = predict(bundle, X)

    sc = Scenario(name="uplift", demand_uplift=1.5)
    scen = apply_scenario(bundle, raw=raw, scenario=sc, baseline=baseline)
    np.testing.assert_allclose(scen, baseline * 1.5, rtol=1e-6, atol=1e-6)
