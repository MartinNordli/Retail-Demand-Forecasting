"""Smoke tests for evaluate.metrics and evaluate.folds."""

import numpy as np
import pandas as pd

from forecastops.evaluate import Fold, make_rolling_folds, rmsle


def test_rmsle_zero_when_perfect():
    y = np.array([0.0, 1.0, 5.0, 100.0])
    assert rmsle(y, y) == 0.0


def test_rmsle_clips_negative_predictions():
    # With negative predictions clipped to 0, the metric stays well-defined.
    score_neg = rmsle(np.array([10.0]), np.array([-5.0]))
    score_zero = rmsle(np.array([10.0]), np.array([0.0]))
    assert score_neg == score_zero


def test_make_rolling_folds_geometry():
    folds = make_rolling_folds(
        train_max_date=pd.Timestamp("2017-08-15"),
        fold_ends=[pd.Timestamp("2017-08-15"), pd.Timestamp("2017-07-31")],
        horizon_days=16,
    )
    assert len(folds) == 2
    f = folds[0]
    assert isinstance(f, Fold)
    # 16-day val window inclusive: val_start = val_end - 15 days
    assert f.val_end == pd.Timestamp("2017-08-15")
    assert f.val_start == pd.Timestamp("2017-07-31")
    assert f.train_end == pd.Timestamp("2017-07-30")
