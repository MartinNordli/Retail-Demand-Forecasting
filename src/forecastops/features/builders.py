"""Feature builders for the Store Sales forecasting model.

All builders consume already-loaded raw frames and return a frame keyed on
``(store_nbr, family, date)`` (or a subset) ready to be merged onto train/test.
Functions never fill NaN with 0 — they leave it for the model to handle, which
both LightGBM and XGBoost do natively.

Originally lived at top-level ``feature_engineering.py``; relocated here as part
of the Phase-2 package refactor. The legacy module is preserved as a shim that
re-exports these names.
"""

from __future__ import annotations

import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Sales lag / rolling features (horizon-safe)
# ---------------------------------------------------------------------------

def build_sales_lag_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    lags: Iterable[int] = (16, 21, 28, 35, 56),
    rolling_specs: Iterable[tuple[int, int]] = ((16, 7), (16, 28)),
) -> pd.DataFrame:
    """Compute leakage-free sales lag/rolling features.

    Every lag is ≥ the test horizon (16 days), so any lookup from a test row
    lands inside known train history.

    Returns a frame with one row per ``(store_nbr, family, date)``.
    """
    cols = ["store_nbr", "family", "date", "sales"]
    train_part = train[cols]
    test_part = test[["store_nbr", "family", "date"]].assign(sales=np.nan)
    combined = (
        pd.concat([train_part, test_part], ignore_index=True)
        .sort_values(["store_nbr", "family", "date"])
        .reset_index(drop=True)
    )

    grp = combined.groupby(["store_nbr", "family"], sort=False)["sales"]
    for lag in lags:
        combined[f"sales_lag_{lag}"] = grp.shift(lag)

    for shift, window in rolling_specs:
        shifted = grp.shift(shift)
        rolled_mean = (
            shifted.groupby([combined["store_nbr"], combined["family"]], sort=False)
            .rolling(window, min_periods=max(1, window // 2))
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )
        rolled_std = (
            shifted.groupby([combined["store_nbr"], combined["family"]], sort=False)
            .rolling(window, min_periods=max(1, window // 2))
            .std()
            .reset_index(level=[0, 1], drop=True)
        )
        combined[f"sales_roll_mean_s{shift}_w{window}"] = rolled_mean
        combined[f"sales_roll_std_s{shift}_w{window}"] = rolled_std

    return combined.drop(columns=["sales"])


# ---------------------------------------------------------------------------
# Promo features — test promos are observable, leads are legal
# ---------------------------------------------------------------------------

def build_promo_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    lags: Iterable[int] = (7, 14, 28),
    leads: Iterable[int] = (1, 7),
    rolling_windows: Iterable[int] = (7, 28),
) -> pd.DataFrame:
    cols = ["store_nbr", "family", "date", "onpromotion"]
    combined = (
        pd.concat([train[cols], test[cols]], ignore_index=True)
        .sort_values(["store_nbr", "family", "date"])
        .reset_index(drop=True)
    )

    grp = combined.groupby(["store_nbr", "family"], sort=False)["onpromotion"]
    for lag in lags:
        combined[f"promo_lag_{lag}"] = grp.shift(lag)
    for lead in leads:
        combined[f"promo_lead_{lead}"] = grp.shift(-lead)
    for window in rolling_windows:
        rolled = (
            grp.shift(1)
            .groupby([combined["store_nbr"], combined["family"]], sort=False)
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )
        combined[f"promo_roll_{window}"] = rolled

    return combined.drop(columns=["onpromotion"])


# ---------------------------------------------------------------------------
# Holiday features — locale-aware + transferred semantics
# ---------------------------------------------------------------------------

def _norm(s: object) -> object:
    if not isinstance(s, str):
        return s
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def build_holiday_features(
    holidays: pd.DataFrame,
    stores: pd.DataFrame,
    date_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return one row per ``(date, store_nbr)`` covering every date in
    ``date_index``. Per-store flags reflect whether each holiday actually
    applies to that store (national / regional / local matching, with
    transferred semantics)."""

    h = holidays.copy()
    h["locale_norm"] = h["locale_name"].map(_norm)

    s = stores.copy()
    s["city_norm"] = s["city"].map(_norm)
    s["state_norm"] = s["state"].map(_norm)

    # Active rows: a holiday "really happened" on its date unless transferred==True.
    # type=='Transfer' rows mark the actual observed date for a previously
    # transferred holiday and should be treated as active.
    h_active = h[(h["transferred"] == False) | (h["type"] == "Transfer")].copy()  # noqa: E712

    rows: list[tuple] = []
    national = h_active[h_active["locale"] == "National"]
    regional = h_active[h_active["locale"] == "Regional"]
    local = h_active[h_active["locale"] == "Local"]

    all_stores = s["store_nbr"].tolist()
    for _, row in national.iterrows():
        for sn in all_stores:
            rows.append((row["date"], sn, row["type"]))
    for _, row in regional.iterrows():
        for sn in s.loc[s["state_norm"] == row["locale_norm"], "store_nbr"]:
            rows.append((row["date"], sn, row["type"]))
    for _, row in local.iterrows():
        for sn in s.loc[s["city_norm"] == row["locale_norm"], "store_nbr"]:
            rows.append((row["date"], sn, row["type"]))

    flags_long = pd.DataFrame(rows, columns=["date", "store_nbr", "type"]) if rows else \
        pd.DataFrame(columns=["date", "store_nbr", "type"])

    if not flags_long.empty:
        flag_types = ["Holiday", "Bridge", "Additional", "Transfer"]
        flags_long["is_holiday"] = flags_long["type"].isin(flag_types).astype(np.int8)
        flags_long["is_event"] = (flags_long["type"] == "Event").astype(np.int8)
        flags_long["is_workday_override"] = (flags_long["type"] == "Work Day").astype(np.int8)
        flags_long["is_bridge"] = (flags_long["type"] == "Bridge").astype(np.int8)
        flags_long["is_additional"] = (flags_long["type"] == "Additional").astype(np.int8)
        agg = (
            flags_long.groupby(["date", "store_nbr"], as_index=False)[
                ["is_holiday", "is_event", "is_workday_override", "is_bridge", "is_additional"]
            ]
            .max()
        )
    else:
        agg = pd.DataFrame(columns=["date", "store_nbr", "is_holiday", "is_event",
                                    "is_workday_override", "is_bridge", "is_additional"])

    full = pd.MultiIndex.from_product(
        [date_index, s["store_nbr"].values],
        names=["date", "store_nbr"],
    ).to_frame(index=False)

    full = full.merge(agg, on=["date", "store_nbr"], how="left")
    flag_cols = ["is_holiday", "is_event", "is_workday_override", "is_bridge", "is_additional"]
    for c in flag_cols:
        full[c] = full[c].fillna(0).astype(np.int8)

    full = full.sort_values(["store_nbr", "date"]).reset_index(drop=True)
    full["days_to_holiday"] = _days_to_next_event(full, "is_holiday", direction="forward")
    full["days_since_holiday"] = _days_to_next_event(full, "is_holiday", direction="backward")
    full["is_holiday_eve"] = (full["days_to_holiday"] == 1).astype(np.int8)

    return full


def _days_to_next_event(df: pd.DataFrame, flag_col: str, direction: str) -> pd.Series:
    """Within each store_nbr, distance in days to the nearest row where
    ``flag_col == 1``. ``direction='forward'`` looks ahead (>=0), ``'backward'``
    looks behind (>=0). NaN if none in that direction."""
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for _, sub in df.groupby("store_nbr", sort=False):
        idx = sub.index.values
        dates = sub["date"].values.astype("datetime64[D]")
        flags = sub[flag_col].values.astype(bool)
        flag_positions = np.where(flags)[0]
        if len(flag_positions) == 0:
            continue
        flag_dates = dates[flag_positions]
        dists = np.full(len(dates), np.nan)
        if direction == "forward":
            ins = np.searchsorted(flag_dates, dates, side="left")
            valid = ins < len(flag_dates)
            dists[valid] = (flag_dates[ins[valid]] - dates[valid]).astype("timedelta64[D]").astype(int)
        else:
            ins = np.searchsorted(flag_dates, dates, side="right") - 1
            valid = ins >= 0
            dists[valid] = (dates[valid] - flag_dates[ins[valid]]).astype("timedelta64[D]").astype(int)
        out.loc[idx] = dists
    return out


# ---------------------------------------------------------------------------
# Out-of-fold historical means
# ---------------------------------------------------------------------------

def build_oof_means(train: pd.DataFrame, val_cutoff: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Historical sales means computed on rows with date < val_cutoff. Use the
    same val_cutoff that defines the validation/test horizon."""
    history = train[train["date"] < val_cutoff].copy()
    history["dow"] = history["date"].dt.dayofweek
    history["month"] = history["date"].dt.month

    sf_dow = (
        history.groupby(["store_nbr", "family", "dow"])["sales"]
        .mean()
        .rename("sf_dow_mean")
        .reset_index()
        .rename(columns={"dow": "day_of_week"})
    )
    sf_month = (
        history.groupby(["store_nbr", "family", "month"])["sales"]
        .mean()
        .rename("sf_month_mean")
        .reset_index()
    )
    family_month = (
        history.groupby(["family", "month"])["sales"]
        .mean()
        .rename("family_month_mean")
        .reset_index()
    )
    return {"sf_dow": sf_dow, "sf_month": sf_month, "family_month": family_month}


# ---------------------------------------------------------------------------
# Special-event flags
# ---------------------------------------------------------------------------

EARTHQUAKE_START = pd.Timestamp("2016-04-16")
EARTHQUAKE_END = pd.Timestamp("2016-05-15")


def build_store_closed_flags(train: pd.DataFrame) -> pd.DataFrame:
    """Per ``(store_nbr, date)``: 1 if every family had zero sales that day."""
    sums = train.groupby(["store_nbr", "date"])["sales"].sum().reset_index()
    sums["store_was_closed"] = (sums["sales"] == 0).astype(np.int8)
    return sums[["store_nbr", "date", "store_was_closed"]]


def build_store_day_promo_count(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Per ``(store_nbr, date)``: total ``onpromotion`` across all families
    that day. Strong proxy for store-wide promotion intensity."""
    cols = ["store_nbr", "date", "onpromotion"]
    combined = pd.concat([train[cols], test[cols]], ignore_index=True)
    out = (
        combined.groupby(["store_nbr", "date"])["onpromotion"]
        .sum()
        .rename("store_day_promo_count")
        .reset_index()
    )
    return out


def build_store_age_features(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Per ``(store_nbr, date)``: ``days_since_store_open``. ``store_open_date``
    is the first date that any family had non-zero sales for that store; for
    stores active from the start of train, this is train's min date."""
    nonzero = train[train["sales"] > 0].groupby("store_nbr")["date"].min().rename("store_open_date")
    open_dates = nonzero.reset_index()

    cols = ["store_nbr", "date"]
    combined = pd.concat([train[cols], test[cols]], ignore_index=True).drop_duplicates()
    combined = combined.merge(open_dates, on="store_nbr", how="left")
    combined["days_since_store_open"] = (
        (combined["date"] - combined["store_open_date"]).dt.days.clip(lower=0)
    )
    return combined[["store_nbr", "date", "days_since_store_open"]]


def add_calendar_event_flags(
    df: pd.DataFrame,
    earthquake_start: pd.Timestamp = EARTHQUAKE_START,
    earthquake_end: pd.Timestamp = EARTHQUAKE_END,
) -> pd.DataFrame:
    df = df.copy()
    df["is_earthquake_window"] = (
        (df["date"] >= earthquake_start) & (df["date"] <= earthquake_end)
    ).astype(np.int8)
    return df


def build_zero_streak_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    window: int = 30,
) -> pd.DataFrame:
    """For each ``(store_nbr, family, date)``, count zero-sales days in the
    trailing ``window`` days. Test rows look back into train history."""
    cols = ["store_nbr", "family", "date", "sales"]
    train_part = train[cols]
    test_part = test[["store_nbr", "family", "date"]].assign(sales=np.nan)
    combined = (
        pd.concat([train_part, test_part], ignore_index=True)
        .sort_values(["store_nbr", "family", "date"])
        .reset_index(drop=True)
    )
    is_zero = (combined["sales"] == 0).astype(float)
    shifted = is_zero.groupby(
        [combined["store_nbr"], combined["family"]], sort=False
    ).shift(1)
    rolled = (
        shifted.groupby([combined["store_nbr"], combined["family"]], sort=False)
        .rolling(window, min_periods=1)
        .sum()
        .reset_index(level=[0, 1], drop=True)
    )
    combined[f"family_zero_streak_{window}"] = rolled
    return combined[["store_nbr", "family", "date", f"family_zero_streak_{window}"]]
