"""Feature-builder regression tests.

These tests guard against the kind of bug that ate 0.04 RMSLE earlier in the
project: silently leaking NaNs into test rows and zeroing them. Run against
the real Kaggle CSVs (cached).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastops.data.loader import load_data_cached
from forecastops.features.builders import build_holiday_features, build_sales_lag_features
from forecastops.features.pipeline import preprocess


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
HAS_DATA = (DATA_DIR / "train.csv").exists()


pytestmark = pytest.mark.skipif(not HAS_DATA, reason="Kaggle CSVs not present")


def test_sales_lag_features_no_test_leakage_into_zeros():
    """Every test row must have a non-NaN ``sales_lag_16``. If any row has
    NaN, the historical 'fill with 0' bug is back."""
    raw = load_data_cached(DATA_DIR)
    lags = build_sales_lag_features(raw.train, raw.test, lags=(16, 21))

    test_keys = raw.test[["store_nbr", "family", "date"]]
    merged = test_keys.merge(lags, on=["store_nbr", "family", "date"], how="left")
    assert merged["sales_lag_16"].isna().sum() == 0, "test rows are missing sales_lag_16"
    assert merged["sales_lag_21"].isna().sum() == 0, "test rows are missing sales_lag_21"


def test_holiday_locale_routing():
    """A Local Quito holiday must only flag stores in city Quito; a Regional
    Pichincha holiday only flags stores in state Pichincha; National flags
    every store. Transferred-on-paper holidays are *not* flagged on their
    nominal date.
    """
    raw = load_data_cached(DATA_DIR)
    full = build_holiday_features(
        raw.holidays, raw.stores,
        date_index=pd.date_range("2013-01-01", "2017-08-31", freq="D"),
    )

    # Pick a known local-Quito holiday: 1742 is the canonical "Fundacion de Quito" date 2013-12-06.
    quito_stores = raw.stores.loc[raw.stores["city"] == "Quito", "store_nbr"].tolist()
    non_quito = raw.stores.loc[raw.stores["city"] != "Quito", "store_nbr"].tolist()

    on_date = full[full["date"] == pd.Timestamp("2013-12-06")]
    assert (on_date.loc[on_date["store_nbr"].isin(quito_stores), "is_holiday"] == 1).all()
    assert (on_date.loc[on_date["store_nbr"].isin(non_quito), "is_holiday"] == 0).all()

    # National Christmas day applies to everyone.
    xmas = full[full["date"] == pd.Timestamp("2014-12-25")]
    assert (xmas["is_holiday"] == 1).all()

    # Transferred-on-paper rows should NOT flag the on-paper date. Find one example
    # from the data: any holiday with transferred=True. That date should have is_holiday=0
    # for all stores (unless overridden by a National holiday on the same day).
    transferred = raw.holidays[
        (raw.holidays["transferred"] == True)  # noqa: E712
        & (raw.holidays["locale"] == "National")
    ]
    if len(transferred) > 0:
        sample = transferred.iloc[0]
        on_transferred_date = full[full["date"] == sample["date"]]
        # Some other (non-transferred) National holiday could overlap; check that
        # at least one store has is_holiday==0 if there is no other event on that date.
        overlapping = raw.holidays[
            (raw.holidays["date"] == sample["date"])
            & (raw.holidays["transferred"] == False)  # noqa: E712
        ]
        if len(overlapping) == 0:
            assert (on_transferred_date["is_holiday"] == 0).all()


def test_preprocess_categorical_dtypes():
    raw = load_data_cached(DATA_DIR)
    train, test = preprocess(raw=raw)
    for col in ["store_nbr", "family", "city", "state", "type", "cluster", "day_of_week", "month"]:
        assert isinstance(train[col].dtype, pd.CategoricalDtype), f"{col} not categorical"
        assert list(train[col].cat.categories) == list(test[col].cat.categories), f"{col} categories misaligned"
