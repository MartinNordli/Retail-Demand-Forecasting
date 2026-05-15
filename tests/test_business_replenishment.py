"""Unit tests for forecastops.business.replenishment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastops.business.replenishment import recommend_orders


@pytest.fixture
def tiny_inputs():
    """Two store-family pairs over 3 days; one all-zero, one with steady demand."""
    forecast = pd.DataFrame({
        "store_nbr": [1, 1, 1, 2, 2, 2],
        "family": ["A", "A", "A", "B", "B", "B"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"] * 2),
        "forecast": [0, 0, 0, 100, 100, 100],
    })
    inventory = pd.DataFrame({
        "store_nbr": [1, 2],
        "family": ["A", "B"],
        "on_hand": [0, 0],
        "on_order": [0, 0],
        "lead_time_days": [3, 3],
        "service_level": [0.95, 0.95],
    })
    demand_std = pd.DataFrame({
        "store_nbr": [1, 2],
        "family": ["A", "B"],
        "demand_std": [0.0, 10.0],
    })
    return forecast, inventory, demand_std


def test_zero_forecast_zero_inventory_no_order(tiny_inputs):
    forecast, inventory, demand_std = tiny_inputs
    plan = recommend_orders(forecast, inventory, demand_std)
    pair_a = plan.df[plan.df["store_nbr"] == 1].iloc[0]
    assert pair_a["recommended_order"] == 0
    assert pair_a["reason_code"] == "sufficient_stock"


def test_steady_demand_safety_stock_formula(tiny_inputs):
    forecast, inventory, demand_std = tiny_inputs
    plan = recommend_orders(forecast, inventory, demand_std)
    pair_b = plan.df[plan.df["store_nbr"] == 2].iloc[0]
    z = 1.6448536269514722  # norm.ppf(0.95)
    expected = 300.0 + z * np.sqrt(3) * 10.0  # ≈ 328.49
    assert pair_b["forecast_lead_time_demand"] == pytest.approx(300.0)
    assert pair_b["safety_stock"] == pytest.approx(z * np.sqrt(3) * 10.0)
    assert pair_b["recommended_order"] == pytest.approx(expected, abs=1e-6)
    assert pair_b["reason_code"] == "order"


def test_structural_zero_pair_forced_to_zero(tiny_inputs):
    forecast, inventory, demand_std = tiny_inputs
    # Even if pair B has positive forecast and zero inventory, mark it as
    # structural-zero. Plan must zero it out.
    sz = {(2, "B")}
    plan = recommend_orders(forecast, inventory, demand_std, structural_zero_pairs=sz)
    pair_b = plan.df[plan.df["store_nbr"] == 2].iloc[0]
    assert pair_b["recommended_order"] == 0.0
    assert pair_b["reason_code"] == "structural_zero"
