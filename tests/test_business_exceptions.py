"""Unit tests for forecastops.business.exceptions."""

from __future__ import annotations

import pandas as pd

from forecastops.business.exceptions import PriorityWeights, prioritize


def _make_inputs(n_days: int = 16):
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    # Pair A: high forecast, low inventory → high stockout risk
    for d in dates:
        rows.append({"store_nbr": 1, "family": "A", "date": d, "forecast": 100.0})
    # Pair B: low forecast, plenty of inventory
    for d in dates:
        rows.append({"store_nbr": 2, "family": "B", "date": d, "forecast": 1.0})
    forecast = pd.DataFrame(rows)

    inventory = pd.DataFrame({
        "store_nbr": [1, 2],
        "family": ["A", "B"],
        "on_hand": [0.0, 1000.0],
        "on_order": [0.0, 0.0],
        "lead_time_days": [3, 3],
        "service_level": [0.95, 0.95],
    })
    demand_std = pd.DataFrame({
        "store_nbr": [1, 2],
        "family": ["A", "B"],
        "demand_std": [10.0, 0.5],
    })
    return forecast, inventory, demand_std


def test_high_volume_low_inventory_pair_ranks_first():
    forecast, inventory, demand_std = _make_inputs()
    table = prioritize(forecast, inventory, demand_std)
    top = table.df.iloc[0]
    assert (top["store_nbr"], top["family"]) == (1, "A")
    # Stockout-risk should be the dominant component for this pair.
    assert top["score_stockout_risk"] >= top["score_volume"]
    assert top["top_reason"] in ("stockout_risk", "volume", "uncertainty")  # weight-dependent


def test_priority_weights_normalised():
    forecast, inventory, demand_std = _make_inputs()
    # Weighting purely on volume should still leave pair A on top (it has 100x the forecast).
    weights = PriorityWeights(volume=1.0, uncertainty=0.0, wow_change=0.0, stockout_risk=0.0)
    table = prioritize(forecast, inventory, demand_std, weights=weights)
    assert (table.df.iloc[0]["store_nbr"], table.df.iloc[0]["family"]) == (1, "A")
    assert table.df.iloc[0]["top_reason"] == "volume"
