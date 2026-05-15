"""Replenishment recommendation.

Uses the standard inventory equation::

    z = norm.ppf(service_level)
    forecast_lead_demand = sum(forecast over the next lead_time_days)
    safety_stock         = z * sqrt(lead_time_days) * demand_std
    recommended_order    = max(0, forecast_lead_demand + safety_stock - on_hand - on_order)

Reason codes are attached so the Phase 4 UI can group rows. The function is
deliberately a per-pair rule, not an optimised policy — that scope is called
out in the PRD's "Limitations & assumptions" section.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


log = logging.getLogger(__name__)


REASON_ORDER = "order"
REASON_SUFFICIENT = "sufficient_stock"
REASON_STRUCTURAL_ZERO = "structural_zero"


@dataclass
class OrderPlan:
    """Per-(store, family) replenishment recommendation."""
    df: pd.DataFrame  # see column list in :func:`recommend_orders`

    def to_csv(self, path) -> None:
        self.df.to_csv(path, index=False)

    def __len__(self) -> int:
        return len(self.df)


def _per_pair_lead_demand(
    forecast_long: pd.DataFrame,
    lead_time_per_pair: pd.DataFrame,
) -> pd.DataFrame:
    """Sum the forecast over the next ``lead_time_days`` *per pair*.

    ``forecast_long`` columns: store_nbr, family, date, forecast (sorted).
    ``lead_time_per_pair`` columns: store_nbr, family, lead_time_days.
    """
    fc = forecast_long.sort_values(["store_nbr", "family", "date"])
    fc["rank"] = fc.groupby(["store_nbr", "family"], observed=True).cumcount() + 1
    fc = fc.merge(lead_time_per_pair, on=["store_nbr", "family"], how="left")
    fc["lead_time_days"] = fc["lead_time_days"].fillna(3).astype(int)
    in_window = fc[fc["rank"] <= fc["lead_time_days"]]
    out = (
        in_window.groupby(["store_nbr", "family"], observed=True)["forecast"]
        .sum()
        .rename("forecast_lead_time_demand")
        .reset_index()
    )
    return out


def recommend_orders(
    forecast_long: pd.DataFrame,
    inventory: pd.DataFrame,
    demand_std: pd.DataFrame,
    *,
    structural_zero_pairs: set[tuple[int, str]] | None = None,
    cap_lead_time_days: int = 16,
) -> OrderPlan:
    """Compute per-pair recommended order quantity.

    Parameters
    ----------
    forecast_long
        Long frame: ``store_nbr, family, date, forecast`` covering the test
        horizon. Sort order does not matter (sorted internally).
    inventory
        From :class:`InventorySnapshot.df`. Columns: ``store_nbr, family,
        on_hand, on_order, lead_time_days, service_level``.
    demand_std
        From :func:`forecastops.business.uncertainty.estimate_demand_std`.
        Columns: ``store_nbr, family, demand_std, n_obs, mean_residual``.
    structural_zero_pairs
        Pairs whose forecast is forced to zero by the post-processing rule.
        These get ``recommended_order=0`` regardless of inventory.
    cap_lead_time_days
        Sanity cap so users can't ask for 365-day cover from a 16-day forecast.
    """
    inv = inventory.copy()
    inv["lead_time_days"] = inv["lead_time_days"].clip(upper=cap_lead_time_days).astype(int)

    lead_demand = _per_pair_lead_demand(
        forecast_long.rename(columns={forecast_long.columns[-1]: "forecast"})
        if "forecast" not in forecast_long.columns else forecast_long.copy(),
        inv[["store_nbr", "family", "lead_time_days"]],
    )

    df = (
        inv.merge(lead_demand, on=["store_nbr", "family"], how="left")
           .merge(demand_std[["store_nbr", "family", "demand_std"]], on=["store_nbr", "family"], how="left")
    )
    df["forecast_lead_time_demand"] = df["forecast_lead_time_demand"].fillna(0.0)
    df["demand_std"] = df["demand_std"].fillna(0.0)

    z = df["service_level"].apply(norm.ppf)
    df["safety_stock"] = (z * np.sqrt(df["lead_time_days"]) * df["demand_std"]).clip(lower=0.0)
    df["recommended_order"] = (
        df["forecast_lead_time_demand"] + df["safety_stock"] - df["on_hand"] - df["on_order"]
    ).clip(lower=0.0)

    df["reason_code"] = REASON_ORDER
    df.loc[df["recommended_order"] == 0, "reason_code"] = REASON_SUFFICIENT
    if structural_zero_pairs:
        keys = pd.MultiIndex.from_frame(df[["store_nbr", "family"]].astype({"store_nbr": int, "family": str}))
        zero_idx = keys.isin(structural_zero_pairs)
        df.loc[zero_idx, "recommended_order"] = 0.0
        df.loc[zero_idx, "reason_code"] = REASON_STRUCTURAL_ZERO

    df["days_of_cover_after_order"] = np.where(
        df["forecast_lead_time_demand"] > 0,
        ((df["on_hand"] + df["on_order"] + df["recommended_order"])
         / (df["forecast_lead_time_demand"] / df["lead_time_days"])).round(1),
        np.inf,
    )

    cols = [
        "store_nbr", "family",
        "recommended_order", "forecast_lead_time_demand", "safety_stock",
        "on_hand", "on_order", "days_of_cover_after_order",
        "lead_time_days", "service_level", "demand_std",
        "reason_code",
    ]
    log.info(
        "OrderPlan: %d pairs, %d to order, %d sufficient, %d structural-zero",
        len(df),
        int((df["reason_code"] == REASON_ORDER).sum()),
        int((df["reason_code"] == REASON_SUFFICIENT).sum()),
        int((df["reason_code"] == REASON_STRUCTURAL_ZERO).sum()),
    )
    return OrderPlan(df=df[cols].reset_index(drop=True))


def predictions_to_long_frame(
    predictions: np.ndarray,
    test_keys: pd.DataFrame,
) -> pd.DataFrame:
    """Stitch a flat prediction vector back onto ``(store_nbr, family, date)``.

    ``test_keys`` is typically ``raw.test[['id', 'store_nbr', 'family',
    'date']]`` aligned with the prediction order.
    """
    out = test_keys[["store_nbr", "family", "date"]].copy()
    out["forecast"] = np.asarray(predictions, dtype=float)
    return out
