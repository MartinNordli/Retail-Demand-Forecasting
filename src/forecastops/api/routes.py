"""HTTP routes — pure transformations on the cached state from :mod:`forecastops.api.app`."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from forecastops import __version__
from forecastops.api.schemas import (
    ExceptionRow,
    ExceptionsRequest,
    ExceptionsResponse,
    ForecastPoint,
    ForecastResponse,
    HealthResponse,
    InventoryRow,
    OrderRow,
    PairKey,
    PairsResponse,
    ReplenishRequest,
    ReplenishResponse,
    ScenarioRequest,
    ScenarioResponse,
    ScenarioSummary,
)
from forecastops.business.exceptions import PriorityWeights, prioritize
from forecastops.business.inventory import InventorySnapshot
from forecastops.business.replenishment import recommend_orders
from forecastops.business.scenarios import Scenario, apply_scenario


log = logging.getLogger(__name__)


def _state(req: Request):
    return req.app.state.fo


def _resolve_inventory(state, rows: list[InventoryRow] | None) -> pd.DataFrame:
    if rows is None or len(rows) == 0:
        return InventorySnapshot.synthetic(state.raw).df
    df = pd.DataFrame([r.model_dump() for r in rows])
    df["lead_time_days"] = df["lead_time_days"].fillna(3).astype(int)
    df["service_level"] = df["service_level"].fillna(0.95).astype(float)
    df["on_hand"] = df["on_hand"].fillna(0).astype(float)
    df["on_order"] = df["on_order"].fillna(0).astype(float)
    return df


def register_routes(app: FastAPI) -> None:
    @app.get("/healthz", response_model=HealthResponse)
    async def healthz(req: Request) -> HealthResponse:
        s = _state(req)
        return HealthResponse(
            status="ok",
            bundle=str(s.bundle_dir),
            trained_at=s.bundle_meta.get("trained_at"),
            forecastops_version=__version__,
            cv_rmsle=s.bundle_meta.get("cv_rmsle"),
        )

    @app.get("/pairs", response_model=PairsResponse)
    async def pairs(req: Request) -> PairsResponse:
        s = _state(req)
        unique = s.test_keys[["store_nbr", "family"]].drop_duplicates()
        unique = unique.sort_values(["store_nbr", "family"])
        return PairsResponse(
            pairs=[
                PairKey(store_nbr=int(r["store_nbr"]), family=str(r["family"]))
                for _, r in unique.iterrows()
            ]
        )

    @app.get("/forecast", response_model=ForecastResponse)
    async def forecast(req: Request, store_nbr: int, family: str) -> ForecastResponse:
        s = _state(req)
        sub = s.forecast_long[
            (s.forecast_long["store_nbr"] == store_nbr) & (s.forecast_long["family"] == family)
        ].sort_values("date")
        if sub.empty:
            raise HTTPException(404, f"no forecast for store_nbr={store_nbr} family={family}")
        return ForecastResponse(
            store_nbr=store_nbr,
            family=family,
            horizon_days=len(sub),
            forecast=[
                ForecastPoint(date=str(pd.Timestamp(d).date()), sales=float(v))
                for d, v in zip(sub["date"], sub["forecast"])
            ],
        )

    @app.post("/replenish", response_model=ReplenishResponse)
    async def replenish(req: Request, body: ReplenishRequest) -> ReplenishResponse:
        s = _state(req)
        inv = _resolve_inventory(s, body.inventory)
        if body.lead_time_days is not None:
            inv["lead_time_days"] = int(body.lead_time_days)
        if body.service_level is not None:
            inv["service_level"] = float(body.service_level)

        plan = recommend_orders(
            forecast_long=s.forecast_long,
            inventory=inv,
            demand_std=s.demand_std,
            structural_zero_pairs=s.structural_zero_pairs,
        )
        rows = [OrderRow(**r) for r in plan.df.to_dict(orient="records")]
        return ReplenishResponse(rows=rows)

    @app.post("/scenario", response_model=ScenarioResponse)
    async def scenario(req: Request, body: ScenarioRequest) -> ScenarioResponse:
        s = _state(req)
        sc = Scenario(
            name=body.name,
            promo_intensity=body.promo_intensity,
            demand_uplift=body.demand_uplift,
            holiday_sensitivity=body.holiday_sensitivity,
            oil_stress=body.oil_stress,
            service_level=body.service_level,
        )
        scenario_pred = apply_scenario(s.bundle, raw=s.raw, scenario=sc, baseline=s.baseline_forecast)
        baseline = s.baseline_forecast

        # Daily totals across all stores/families for a quick chart.
        daily_b = s.test_keys.assign(p=baseline).groupby("date")["p"].sum().sort_index()
        daily_s = s.test_keys.assign(p=scenario_pred).groupby("date")["p"].sum().sort_index()

        baseline_total = float(baseline.sum())
        scenario_total = float(scenario_pred.sum())
        delta_pct = float((scenario_total - baseline_total) / baseline_total * 100.0) if baseline_total > 0 else 0.0
        return ScenarioResponse(
            name=body.name,
            summary=ScenarioSummary(
                baseline_total=baseline_total,
                scenario_total=scenario_total,
                delta_pct=delta_pct,
            ),
            dates=[str(pd.Timestamp(d).date()) for d in daily_b.index],
            daily_baseline=[float(x) for x in daily_b.values],
            daily_scenario=[float(x) for x in daily_s.values],
        )

    @app.post("/exceptions", response_model=ExceptionsResponse)
    async def exceptions_route(req: Request, body: ExceptionsRequest) -> ExceptionsResponse:
        s = _state(req)
        inv = _resolve_inventory(s, body.inventory)
        weights = PriorityWeights(
            volume=body.weight_volume,
            uncertainty=body.weight_uncertainty,
            wow_change=body.weight_wow_change,
            stockout_risk=body.weight_stockout_risk,
        )
        table = prioritize(
            forecast_long=s.forecast_long,
            inventory=inv,
            demand_std=s.demand_std,
            weights=weights,
            top=body.top,
        )
        rows = []
        for r in table.df.to_dict(orient="records"):
            # ExceptionRow only carries a curated subset
            rows.append(ExceptionRow(
                store_nbr=int(r["store_nbr"]),
                family=str(r["family"]),
                priority=float(r["priority"]),
                score_volume=float(r["score_volume"]),
                score_uncertainty=float(r["score_uncertainty"]),
                score_wow_change=float(r["score_wow_change"]),
                score_stockout_risk=float(r["score_stockout_risk"]),
                total_forecast=float(r["total_forecast"]),
                on_hand=float(r["on_hand"]),
                on_order=float(r["on_order"]),
                demand_std=float(r["demand_std"]),
                top_reason=str(r["top_reason"]),
            ))
        return ExceptionsResponse(rows=rows)
