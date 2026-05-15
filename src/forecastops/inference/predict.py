"""Inference using a saved ModelBundle."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from forecastops.training.bundle import ModelBundle


log = logging.getLogger(__name__)


def predict(bundle: ModelBundle, X_test: pd.DataFrame) -> np.ndarray:
    """Run all heads, average bagged seeds, apply ensemble weights, clip
    negatives to zero. Returns an ``np.ndarray`` aligned with X_test rows."""
    # Reorder columns to match training order; missing columns -> KeyError
    X = X_test[bundle.feature_names]

    lgb_log_preds = [np.clip(np.expm1(m.predict(X)), 0, None) for m in bundle.lgb_log]
    p_lgb_log = np.mean(lgb_log_preds, axis=0)

    p_lgb_tw = np.clip(bundle.lgb_tweedie.predict(X), 0, None)

    xgb_preds = [np.clip(np.expm1(m.predict(X)), 0, None) for m in bundle.xgb_log]
    p_xgb = np.mean(xgb_preds, axis=0)

    w = bundle.weights
    blend = w.lgb_log * p_lgb_log + w.lgb_tweedie * p_lgb_tw + w.xgb_log * p_xgb
    return np.clip(blend, 0, None)
