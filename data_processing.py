"""Preprocessing: load raw frames and assemble the modelling-ready train/test
matrices. Categorical columns are kept as ``category`` dtype so LightGBM/XGBoost
can use native categorical splits."""

from __future__ import annotations

import pandas as pd

import feature_engineering as fe


CATEGORICAL_COLUMNS = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
    "day_of_week",
    "month",
]


def load_data(dataset_path: str = "data/"):
    train = pd.read_csv(dataset_path + "train.csv", parse_dates=["date"])
    test = pd.read_csv(dataset_path + "test.csv", parse_dates=["date"])
    stores = pd.read_csv(dataset_path + "stores.csv")
    oil = pd.read_csv(dataset_path + "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(dataset_path + "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(dataset_path + "transactions.csv", parse_dates=["date"])
    return train, test, stores, oil, holidays, transactions


def _prepare_oil(oil: pd.DataFrame, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    oil = (
        oil.set_index("date")
        .reindex(date_index)
        .rename_axis("date")
        .reset_index()
    )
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
    dataset_path: str = "data/",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build feature matrices for train and test.

    ``val_cutoff`` controls which rows are used to compute OOF historical means.
    Pass the start date of the validation/test window so means stay strictly
    out-of-fold. If None, defaults to ``test["date"].min()`` so means are
    computed over the full train history (correct for the final submission run).
    """
    train, test, stores, oil, holidays, transactions = load_data(dataset_path)

    if val_cutoff is None:
        val_cutoff = test["date"].min()
    val_cutoff = pd.Timestamp(val_cutoff)

    # Master date range: cover all dates in train + test for oil reindex / holidays.
    all_dates = pd.date_range(
        min(train["date"].min(), test["date"].min()),
        max(train["date"].max(), test["date"].max()),
        freq="D",
    )

    # Aux frames
    oil = _prepare_oil(oil, all_dates)
    trans_avg, trans_store = _prepare_transactions(transactions)
    holiday_features = fe.build_holiday_features(holidays, stores, all_dates)
    closed_flags = fe.build_store_closed_flags(train)
    store_day_promo = fe.build_store_day_promo_count(train, test)
    store_age = fe.build_store_age_features(train, test)

    # Sales lag/rolling, promo, zero-streak — computed on combined train+test
    sales_lags = fe.build_sales_lag_features(train, test)
    promo = fe.build_promo_features(train, test)
    zero_streaks = fe.build_zero_streak_features(train, test)

    # OOF historical means (strictly < val_cutoff)
    means = fe.build_oof_means(train, val_cutoff)

    # Time features ---------------------------------------------------------
    for df in (train, test):
        df["day_of_week"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
        df["day_of_year"] = df["date"].dt.dayofyear
        df["is_payday"] = df["date"].dt.day.isin([15, 16, 30, 31, 1]).astype("int8")

    train_start = train["date"].min()
    for df in (train, test):
        df["days_since_start"] = (df["date"] - train_start).dt.days

    # Merge auxiliary frames -----------------------------------------------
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
        df = fe.add_calendar_event_flags(df)
        return df

    train = attach(train)
    test = attach(test)

    # store_was_closed defaults to 0 for test rows (we don't know yet)
    for df in (train, test):
        df["store_was_closed"] = df["store_was_closed"].fillna(0).astype("int8")

    # Categorical dtype ----------------------------------------------------
    all_categories = {col: sorted(set(train[col].dropna().unique()) | set(test[col].dropna().unique()))
                      for col in CATEGORICAL_COLUMNS if col in train.columns}
    for col, cats in all_categories.items():
        train[col] = pd.Categorical(train[col], categories=cats)
        test[col] = pd.Categorical(test[col], categories=cats)

    return train, test
