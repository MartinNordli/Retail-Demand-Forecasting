"""Inventory snapshot — load/validate a CSV provided by the user, or
synthesize a plausible default from training history.

The Kaggle dataset has no real inventory data; everything in this module is a
deliberate simulation, documented in :doc:`PRD <docs/PRD>` under
"Limitations & assumptions".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forecastops.data.loader import RawData


log = logging.getLogger(__name__)


REQUIRED_COLS = ("store_nbr", "family", "on_hand", "on_order")
OPTIONAL_COLS = ("lead_time_days", "service_level")


@dataclass
class InventorySnapshot:
    """Long frame keyed on ``(store_nbr, family)`` carrying inventory state
    for every test-horizon pair."""
    df: pd.DataFrame  # columns: store_nbr, family, on_hand, on_order, lead_time_days, service_level

    @classmethod
    def from_csv(
        cls,
        path: Path | str,
        *,
        default_lead_time_days: int = 3,
        default_service_level: float = 0.95,
    ) -> InventorySnapshot:
        """Load and validate an inventory CSV. Optional columns
        (``lead_time_days``, ``service_level``) fall back to the supplied
        defaults if missing or null."""
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"inventory CSV missing required columns: {missing}")

        df = df.copy()
        if "lead_time_days" not in df.columns:
            df["lead_time_days"] = default_lead_time_days
        else:
            df["lead_time_days"] = df["lead_time_days"].fillna(default_lead_time_days).astype(int)
        if "service_level" not in df.columns:
            df["service_level"] = default_service_level
        else:
            df["service_level"] = df["service_level"].fillna(default_service_level).astype(float)

        for c in ("on_hand", "on_order"):
            df[c] = df[c].fillna(0).astype(float).clip(lower=0)
        df["store_nbr"] = df["store_nbr"].astype(int)
        df["family"] = df["family"].astype(str)
        return cls(df=df[list(REQUIRED_COLS) + list(OPTIONAL_COLS)])

    @classmethod
    def synthetic(
        cls,
        raw: RawData,
        *,
        days_of_cover: int = 14,
        lead_time_days: int = 3,
        service_level: float = 0.95,
        history_window_days: int = 30,
    ) -> InventorySnapshot:
        """Build a plausible default snapshot from training history.

        ``on_hand`` = ``days_of_cover × mean(daily sales over the last
        ``history_window_days`` days of train)``. ``on_order = 0``. Pairs
        with zero recent sales get ``on_hand = 0``.
        """
        train_max = raw.train["date"].max()
        cutoff = train_max - pd.Timedelta(days=history_window_days - 1)
        recent = raw.train[raw.train["date"] >= cutoff]
        per_pair_mean = (
            recent.groupby(["store_nbr", "family"], observed=True)["sales"]
            .mean()
            .rename("mean_daily")
            .reset_index()
        )

        # Cover every pair appearing in the test horizon.
        test_pairs = (
            raw.test[["store_nbr", "family"]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        snap = test_pairs.merge(per_pair_mean, on=["store_nbr", "family"], how="left")
        snap["mean_daily"] = snap["mean_daily"].fillna(0.0)
        snap["on_hand"] = (snap["mean_daily"] * days_of_cover).round().astype(float)
        snap["on_order"] = 0.0
        snap["lead_time_days"] = int(lead_time_days)
        snap["service_level"] = float(service_level)
        snap = snap.drop(columns=["mean_daily"])
        snap["store_nbr"] = snap["store_nbr"].astype(int)
        snap["family"] = snap["family"].astype(str)
        log.info(
            "Synthesized inventory for %d (store, family) pairs (days_of_cover=%d)",
            len(snap), days_of_cover,
        )
        return cls(df=snap[list(REQUIRED_COLS) + list(OPTIONAL_COLS)])

    def to_csv(self, path: Path | str) -> None:
        self.df.to_csv(path, index=False)

    def to_frame(self) -> pd.DataFrame:
        return self.df.copy()

    def assert_covers(self, raw: RawData) -> None:
        """Raise if any (store, family) in the test horizon is missing."""
        test_pairs = set(map(tuple, raw.test[["store_nbr", "family"]].drop_duplicates().to_numpy()))
        have = set(map(tuple, self.df[["store_nbr", "family"]].astype({"store_nbr": int, "family": str}).to_numpy()))
        missing = test_pairs - have
        if missing:
            raise ValueError(f"inventory missing {len(missing)} pairs (sample: {list(missing)[:3]})")
