"""Post-processing: structural-zero rule.

For each ``(store_nbr, family)`` whose train sales were zero on every day in
the trailing ``window_days`` before test_start, force test predictions to 0.
Extracted from ``main.ipynb`` cell 10.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


def apply_structural_zeros(
    predictions: np.ndarray,
    raw_train: pd.DataFrame,
    raw_test: pd.DataFrame,
    test_ids: np.ndarray,
    window_days: int = 60,
) -> np.ndarray:
    """``predictions`` and ``test_ids`` are aligned (same length, same order).
    Returns a new prediction array with structural zeros applied and clipped
    to non-negative."""
    test_start = raw_test["date"].min()
    window_start = test_start - pd.Timedelta(days=window_days)

    recent = raw_train[(raw_train["date"] >= window_start) & (raw_train["date"] < test_start)]
    max_recent = recent.groupby(["store_nbr", "family"])["sales"].max().reset_index()
    zero_pairs = max_recent.loc[max_recent["sales"] == 0, ["store_nbr", "family"]]

    test_with_id = raw_test[["id", "store_nbr", "family"]].merge(
        zero_pairs.assign(force_zero=1), on=["store_nbr", "family"], how="left"
    )

    # Align force_zero flags to the order of test_ids
    flag_by_id = dict(zip(test_with_id["id"].values, test_with_id["force_zero"].fillna(0).astype(bool).values))
    force_mask = np.array([flag_by_id[tid] for tid in test_ids], dtype=bool)

    out = predictions.copy()
    out[force_mask] = 0.0
    out = np.clip(out, 0, None)
    log.info(
        "Forced zero on %d of %d test rows (%.1f%%)",
        int(force_mask.sum()), len(out), force_mask.mean() * 100,
    )
    return out
