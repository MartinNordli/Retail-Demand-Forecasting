"""Backwards-compat shim — real code lives in :mod:`forecastops.features.builders`."""

from forecastops.features.builders import (
    EARTHQUAKE_END,
    EARTHQUAKE_START,
    add_calendar_event_flags,
    build_holiday_features,
    build_oof_means,
    build_promo_features,
    build_sales_lag_features,
    build_store_age_features,
    build_store_closed_flags,
    build_store_day_promo_count,
    build_zero_streak_features,
)

__all__ = [
    "EARTHQUAKE_END",
    "EARTHQUAKE_START",
    "add_calendar_event_flags",
    "build_holiday_features",
    "build_oof_means",
    "build_promo_features",
    "build_sales_lag_features",
    "build_store_age_features",
    "build_store_closed_flags",
    "build_store_day_promo_count",
    "build_zero_streak_features",
]
