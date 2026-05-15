"""Time-series fold splitter and CV best-iteration averaging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Fold:
    train_end: pd.Timestamp   # last date included in training (inclusive)
    val_start: pd.Timestamp
    val_end: pd.Timestamp     # inclusive


def make_rolling_folds(
    train_max_date: pd.Timestamp,
    fold_ends: list[pd.Timestamp],
    horizon_days: int = 16,
) -> list[Fold]:
    """Build a list of folds whose validation windows end at ``fold_ends`` and
    span ``horizon_days`` (inclusive)."""
    folds: list[Fold] = []
    for end in fold_ends:
        val_end = pd.Timestamp(end)
        val_start = val_end - pd.Timedelta(days=horizon_days - 1)
        train_end = val_start - pd.Timedelta(days=1)
        folds.append(Fold(train_end=train_end, val_start=val_start, val_end=val_end))
    return folds


def cv_best_iter(
    folds: list[Fold],
    fold_runner: Callable[[Fold], int],
    inflate: float = 1.1,
) -> int:
    """Run ``fold_runner`` per fold, average the returned best-iteration counts,
    inflate by ``inflate`` and round."""
    iters = [fold_runner(f) for f in folds]
    return int(round(np.mean(iters) * inflate))
