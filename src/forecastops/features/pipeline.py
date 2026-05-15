"""End-to-end preprocessing: load raw frames and assemble modelling-ready
train/test matrices. Categorical columns are kept as ``category`` dtype so
LightGBM/XGBoost can use native categorical splits.

Replaces the legacy ``data_processing.preprocess`` function while remaining
backwards-compatible: same signature, same return shape, same column names.
The main improvement is that raw frames go through the cached loader, so
calling ``preprocess`` repeatedly during CV no longer re-reads 120 MB of CSVs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from forecastops.data.loader import RawData, load_data_cached
from forecastops.features import builders as fe


CATEGORICAL_COLUMNS: list[str] = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
    "day_of_week",
    "month",
]


def _prepare_oil(oil: pd.DataFrame, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    oil = oil.set_index("date").reindex(date_index).rename_axis("date").reset_index()
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate().bfill().ffill()
    oil["oil_7d"] = oil["dcoilwtico"].rolling(7, min_periods=1).mean()
    oil["oil_30d"] = oil["dcoilwtico"].rolling(30, min_periods=1).mean()
    oil["oil_momentum"] = oil["oil_7d"] / oil["oil_30d"]
    return oil


def _prepare_transactions(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    trans_avg = (
        transactions.groupby(["store_nbr", transactions["date"].dt.dayofweek])["transactions"]
        .mean()
        .rename("avg_transactions_by_dow")
        .reset_index()
        .rename(columns={"date": "day_of_week"})
    )
    trans_store = (
        transactions.groupby("store_nbr")["transactions"]
        .mean()
        .rename("avg_transactions_store")
        .reset_index()
    )
    return trans_avg, trans_store


def preprocess(
    val_cutoff: pd.Timestamp | None = None,
    dataset_path: str | Path = "data/",
    *,
    raw: RawData | None = None,
    payday_days: tuple[int, ...] = (15, 16, 30, 31, 1),
    earthquake_window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build feature matrices for train and test.

    Parameters
    ----------
    val_cutoff
        Start date of the validation/test window. OOF historical means are
        computed strictly on rows with ``date < val_cutoff``. Defaults to
        ``test["date"].min()`` (full train history).
    dataset_path
        Where the raw CSVs live. Ignored if ``raw`` is supplied.
    raw
        Pre-loaded ``RawData`` (avoids a second CSV read in tight loops).
    payday_days
        Days of month considered paydays in Ecuador. Configurable so the
        same code can run on non-Ecuadorian datasets.
    earthquake_window
        ``(start, end)`` for the 2016 earthquake spike. Defaults to the
        builders' module-level constants.
    """
    raw = raw if raw is not None else load_data_cached(dataset_path)
    train = raw.train.copy()
    test = raw.test.copy()
    stores = raw.stores
    oil = raw.oil
    holidays = raw.holidays
    transactions = raw.transactions

    if val_cutoff is None:
        val_cutoff = test["date"].min()
    val_cutoff = pd.Timestamp(val_cutoff)

    all_dates = pd.date_range(
        min(train["date"].min(), test["date"].min()),
        max(train["date"].max(), test["date"].max()),
        freq="D",
    )

    oil = _prepare_oil(oil, all_dates)
    trans_avg, trans_store = _prepare_transactions(transactions)
    holiday_features = fe.build_holiday_features(holidays, stores, all_dates)
    closed_flags = fe.build_store_closed_flags(train)
    store_day_promo = fe.build_store_day_promo_count(train, test)
    store_age = fe.build_store_age_features(train, test)

    sales_lags = fe.build_sales_lag_features(train, test)
    promo = fe.build_promo_features(train, test)
    zero_streaks = fe.build_zero_streak_features(train, test)

    means = fe.build_oof_means(train, val_cutoff)

    for df in (train, test):
        df["day_of_week"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
        df["day_of_year"] = df["date"].dt.dayofyear
        df["is_payday"] = df["date"].dt.day.isin(list(payday_days)).astype("int8")

    train_start = train["date"].min()
    for df in (train, test):
        df["days_since_start"] = (df["date"] - train_start).dt.days

    eq_kwargs = {}
    if earthquake_window is not None:
        eq_kwargs = {
            "earthquake_start": pd.Timestamp(earthquake_window[0]),
            "earthquake_end": pd.Timestamp(earthquake_window[1]),
        }

    def attach(df: pd.DataFrame) -> pd.DataFrame:
        df = df.merge(stores, on="store_nbr", how="left")
        df = df.merge(trans_avg, on=["store_nbr", "day_of_week"], how="left")
        df = df.merge(trans_store, on="store_nbr", how="left")
        df = df.merge(oil, on="date", how="left")
        df = df.merge(holiday_features, on=["date", "store_nbr"], how="left")
        df = df.merge(closed_flags, on=["store_nbr", "date"], how="left")
        df = df.merge(store_day_promo, on=["store_nbr", "date"], how="left")
        df = df.merge(store_age, on=["store_nbr", "date"], how="left")
        df = df.merge(sales_lags, on=["store_nbr", "family", "date"], how="left")
        df = df.merge(promo, on=["store_nbr", "family", "date"], how="left")
        df = df.merge(zero_streaks, on=["store_nbr", "family", "date"], how="left")
        df = df.merge(means["sf_dow"], on=["store_nbr", "family", "day_of_week"], how="left")
        df = df.merge(means["sf_month"], on=["store_nbr", "family", "month"], how="left")
        df = df.merge(means["family_month"], on=["family", "month"], how="left")
        df = fe.add_calendar_event_flags(df, **eq_kwargs)
        return df

    train = attach(train)
    test = attach(test)

    for df in (train, test):
        df["store_was_closed"] = df["store_was_closed"].fillna(0).astype("int8")

    all_categories = {
        col: sorted(set(train[col].dropna().unique()) | set(test[col].dropna().unique()))
        for col in CATEGORICAL_COLUMNS
        if col in train.columns
    }
    for col, cats in all_categories.items():
        train[col] = pd.Categorical(train[col], categories=cats)
        test[col] = pd.Categorical(test[col], categories=cats)

    return train, test
