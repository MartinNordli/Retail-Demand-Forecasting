"""Backwards-compat shim — real code lives in :mod:`forecastops.evaluate`."""

from forecastops.evaluate.folds import Fold, cv_best_iter, make_rolling_folds
from forecastops.evaluate.metrics import rmsle

__all__ = ["Fold", "cv_best_iter", "make_rolling_folds", "rmsle"]
