"""Exception prioritization — rank store-family pairs by composite risk
so the planner has a daily action queue.

Four normalized signals (each rank-percentile across pairs, except stockout
risk which is already in [0, 1]):

==================  ===============================================================
score_volume        rank-pct of total 16-day forecast
score_uncertainty   rank-pct of demand_std
score_wow_change    rank-pct of |week-2 − week-1| / week-1
score_stockout_risk 1 − Φ((on_hand + on_order − μ_lead) / (σ × √lead))
==================  ===============================================================

Composite priority = weighted sum (default weights favour stockout risk).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriorityWeights:
    volume: float = 0.2
    uncertainty: float = 0.2
    wow_change: float = 0.2
    stockout_risk: float = 0.4

    def normalised(self) -> tuple[float, float, float, float]:
        s = self.volume + self.uncertainty + self.wow_change + self.stockout_risk
        if s <= 0:
            raise ValueError("priority weights must sum to a positive number")
        return (self.volume / s, self.uncertainty / s, self.wow_change / s, self.stockout_risk / s)


@dataclass
class ExceptionTable:
    df: pd.DataFrame  # see column list in :func:`prioritize`

    def to_csv(self, path) -> None:
        self.df.to_csv(path, index=False)

    def __len__(self) -> int:
        return len(self.df)


def _rank_pct(s: pd.Series) -> pd.Series:
    """Average-rank percentile in [0, 1]. NaN-safe."""
    return s.rank(pct=True, method="average", na_option="keep").fillna(0.0)


def _per_pair_summary(forecast_long: pd.DataFrame) -> pd.DataFrame:
    """Compute total / week-1 / week-2 forecast per pair."""
    fc = forecast_long.sort_values(["store_nbr", "family", "date"]).copy()
    fc["rank"] = fc.groupby(["store_nbr", "family"], observed=True).cumcount() + 1
    fc["bucket"] = np.where(fc["rank"] <= 7, "w1", np.where(fc["rank"] <= 14, "w2", "tail"))

    agg = (
        fc.groupby(["store_nbr", "family", "bucket"], observed=True)["forecast"]
        .sum()
        .unstack(fill_value=0.0)
        .reset_index()
    )
    for col in ("w1", "w2", "tail"):
        if col not in agg.columns:
            agg[col] = 0.0
    agg["total_forecast"] = agg["w1"] + agg["w2"] + agg["tail"]
    return agg[["store_nbr", "family", "w1", "w2", "total_forecast"]]


def prioritize(
    forecast_long: pd.DataFrame,
    inventory: pd.DataFrame,
    demand_std: pd.DataFrame,
    weights: PriorityWeights | None = None,
    *,
    top: int | None = None,
) -> ExceptionTable:
    """Rank store-family pairs by composite priority.

    Parameters
    ----------
    forecast_long
        ``store_nbr, family, date, forecast`` over the test horizon.
    inventory
        :class:`InventorySnapshot.df`.
    demand_std
        Output of :func:`forecastops.business.uncertainty.estimate_demand_std`.
    weights
        :class:`PriorityWeights`. Default favours stockout risk.
    top
        If set, return only the top-N rows by descending priority.
    """
    weights = weights or PriorityWeights()
    w_vol, w_unc, w_wow, w_stk = weights.normalised()

    summary = _per_pair_summary(forecast_long)
    df = summary.merge(inventory, on=["store_nbr", "family"], how="left")
    df = df.merge(demand_std[["store_nbr", "family", "demand_std"]], on=["store_nbr", "family"], how="left")
    df["demand_std"] = df["demand_std"].fillna(0.0)
    for col in ("on_hand", "on_order", "lead_time_days", "service_level"):
        if df[col].isna().any():
            df[col] = df[col].fillna(0.0)

    # --- score_volume -----------------------------------------------------
    df["score_volume"] = _rank_pct(df["total_forecast"])

    # --- score_uncertainty -----------------------------------------------
    df["score_uncertainty"] = _rank_pct(df["demand_std"])

    # --- score_wow_change -------------------------------------------------
    denom = df["w1"].replace(0, np.nan)
    df["wow_change"] = ((df["w2"] - df["w1"]).abs() / denom).fillna(0.0)
    df["score_wow_change"] = _rank_pct(df["wow_change"])

    # --- score_stockout_risk ---------------------------------------------
    # P(demand over lead time > on_hand + on_order)
    lead = df["lead_time_days"].clip(lower=1).astype(int)
    mu_lead = df["w1"] * (lead / 7.0)              # rough scaling: week-1 demand pro-rated
    sigma_lead = df["demand_std"] * np.sqrt(lead)
    capacity = df["on_hand"] + df["on_order"]
    z = np.where(sigma_lead > 0, (capacity - mu_lead) / sigma_lead, np.inf)
    df["score_stockout_risk"] = (1.0 - norm.cdf(z)).clip(0.0, 1.0)

    # --- composite priority ----------------------------------------------
    df["priority"] = (
        w_vol * df["score_volume"]
        + w_unc * df["score_uncertainty"]
        + w_wow * df["score_wow_change"]
        + w_stk * df["score_stockout_risk"]
    )

    # --- top reason -------------------------------------------------------
    contribs = pd.DataFrame({
        "volume":        w_vol * df["score_volume"],
        "uncertainty":   w_unc * df["score_uncertainty"],
        "wow_change":    w_wow * df["score_wow_change"],
        "stockout_risk": w_stk * df["score_stockout_risk"],
    })
    df["top_reason"] = contribs.idxmax(axis=1).values

    cols = [
        "store_nbr", "family", "priority",
        "score_volume", "score_uncertainty", "score_wow_change", "score_stockout_risk",
        "total_forecast", "w1", "w2", "wow_change", "on_hand", "on_order", "demand_std",
        "top_reason",
    ]
    out = df[cols].sort_values("priority", ascending=False).reset_index(drop=True)
    if top is not None:
        out = out.head(top).reset_index(drop=True)

    log.info("ExceptionTable: %d rows; top_reason counts=%s", len(out), out["top_reason"].value_counts().to_dict())
    return ExceptionTable(df=out)
