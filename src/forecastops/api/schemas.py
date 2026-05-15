"""Pydantic v2 request / response models for the FastAPI surface."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# --- shared inventory row ----------------------------------------------------

class InventoryRow(BaseModel):
    store_nbr: int
    family: str
    on_hand: float = 0.0
    on_order: float = 0.0
    lead_time_days: int | None = None
    service_level: float | None = None


# --- /healthz ----------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    bundle: str
    trained_at: str | None = None
    forecastops_version: str
    cv_rmsle: float | None = None


# --- /pairs ------------------------------------------------------------------

class PairKey(BaseModel):
    store_nbr: int
    family: str


class PairsResponse(BaseModel):
    pairs: list[PairKey]


# --- /forecast ---------------------------------------------------------------

class ForecastPoint(BaseModel):
    date: str
    sales: float


class ForecastResponse(BaseModel):
    store_nbr: int
    family: str
    horizon_days: int
    forecast: list[ForecastPoint]


# --- /replenish --------------------------------------------------------------

class ReplenishRequest(BaseModel):
    inventory: list[InventoryRow] | None = None
    lead_time_days: int | None = None
    service_level: float | None = None


class OrderRow(BaseModel):
    store_nbr: int
    family: str
    recommended_order: float
    forecast_lead_time_demand: float
    safety_stock: float
    on_hand: float
    on_order: float
    days_of_cover_after_order: float
    lead_time_days: int
    service_level: float
    demand_std: float
    reason_code: Literal["order", "sufficient_stock", "structural_zero"]


class ReplenishResponse(BaseModel):
    rows: list[OrderRow]


# --- /scenario ---------------------------------------------------------------

class ScenarioRequest(BaseModel):
    name: str = "scenario"
    promo_intensity: float = 1.0
    demand_uplift: float = 1.0
    holiday_sensitivity: float = 1.0
    oil_stress: float = 1.0
    service_level: float | None = None


class ScenarioSummary(BaseModel):
    baseline_total: float
    scenario_total: float
    delta_pct: float


class ScenarioResponse(BaseModel):
    name: str
    summary: ScenarioSummary
    dates: list[str]
    daily_baseline: list[float]
    daily_scenario: list[float]


# --- /exceptions -------------------------------------------------------------

class ExceptionsRequest(BaseModel):
    inventory: list[InventoryRow] | None = None
    top: int = Field(50, ge=1, le=1000)
    weight_volume: float = 0.2
    weight_uncertainty: float = 0.2
    weight_wow_change: float = 0.2
    weight_stockout_risk: float = 0.4


class ExceptionRow(BaseModel):
    store_nbr: int
    family: str
    priority: float
    score_volume: float
    score_uncertainty: float
    score_wow_change: float
    score_stockout_risk: float
    total_forecast: float
    on_hand: float
    on_order: float
    demand_std: float
    top_reason: str


class ExceptionsResponse(BaseModel):
    rows: list[ExceptionRow]
