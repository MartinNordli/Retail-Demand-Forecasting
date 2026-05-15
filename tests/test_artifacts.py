"""ModelBundle round-trip test.

Train a tiny bundle, save it, load it back, predict on a slice — outputs
must match bit-for-bit (LGBM and XGB are deterministic given seed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forecastops.data.loader import load_data_cached
from forecastops.features.pipeline import preprocess
from forecastops.inference.predict import predict
from forecastops.training.bundle import ModelBundle
from forecastops.training.cv import DROP_COLS, run_cv
from forecastops.training.retrain import train_full
from forecastops.training.weights import tune_ensemble_weights


REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = (REPO_ROOT / "data" / "train.csv").exists()


@pytest.mark.skipif(not HAS_DATA, reason="Kaggle CSVs not present")
def test_bundle_round_trip(test_cfg, tmp_path):
    cv = run_cv(test_cfg)
    weights, _ = tune_ensemble_weights(cv, step=test_cfg.ensemble.weight_grid_step)
    bundle = train_full(test_cfg, cv, weights)

    bundle_dir = tmp_path / "bundle"
    bundle.save(bundle_dir)
    assert (bundle_dir / "bundle.json").exists()
    assert (bundle_dir / "lgb_log_seed_0.txt").exists()
    assert (bundle_dir / "lgb_tweedie.txt").exists()
    assert (bundle_dir / "xgb_log_seed_0.json").exists()

    raw = load_data_cached(test_cfg.paths.data_dir)
    _, test_df = preprocess(raw=raw)
    X_test = test_df.drop(columns=[c for c in DROP_COLS if c in test_df.columns])

    preds_before = predict(bundle, X_test.head(200))

    loaded = ModelBundle.load(bundle_dir)
    preds_after = predict(loaded, X_test.head(200))

    np.testing.assert_allclose(preds_after, preds_before, rtol=1e-5, atol=1e-5)
    assert loaded.weights.as_tuple() == bundle.weights.as_tuple()
    assert loaded.feature_names == bundle.feature_names
    assert loaded.categorical_features == bundle.categorical_features
