"""Tune ensemble weights on the concatenated CV predictions.

Extracted from ``main.ipynb`` cell 7 — same grid search, now configurable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import product

import numpy as np

from forecastops.evaluate.metrics import rmsle
from forecastops.training.cv import CvResult


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeightTriple:
    lgb_log: float
    lgb_tweedie: float
    xgb_log: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.lgb_log, self.lgb_tweedie, self.xgb_log)


def tune_ensemble_weights(cv: CvResult, step: float = 0.05) -> tuple[WeightTriple, float]:
    """Grid-search weights (a, b, c) ∈ [0, 1]³, sum=1, in increments of `step`.
    Returns the best weights and the corresponding pooled CV RMSLE."""
    truth = cv.truth
    p_log = cv.stacked("lgb_log")
    p_tw = cv.stacked("lgb_tweedie")
    p_xgb = cv.stacked("xgb_log")

    grid = np.arange(0.0, 1.0 + 1e-9, step)
    best: tuple[WeightTriple, float] | None = None
    for a, b, c in product(grid, repeat=3):
        if abs(a + b + c - 1.0) > 1e-6:
            continue
        blend = a * p_log + b * p_tw + c * p_xgb
        score = rmsle(truth, blend)
        if best is None or score < best[1]:
            best = (WeightTriple(round(float(a), 4), round(float(b), 4), round(float(c), 4)), score)

    assert best is not None, "weight grid produced no candidate (step misconfigured?)"
    log.info("Best ensemble weights: %s  RMSLE=%.4f", best[0], best[1])
    return best
