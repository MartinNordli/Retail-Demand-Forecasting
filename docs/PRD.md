# ForecastOps for Retail — Product Requirements Document

**Tagline:** A production-style retail demand-planning platform built around a strong forecasting engine.

**Status:** v0.2 (Phase 2 of 5). The Kaggle Store Sales dataset (54 Ecuadorian grocery stores × 33 product families, 2013-01-01 → 2017-08-15) is used as a stand-in for a mid-size grocery chain's history.

---

## User

A **demand planner** at a mid-size grocery chain. Their week is spent answering: how much of each product family should each store order in the next 1–2 weeks, given expected demand, current stock, lead times, planned promotions, and seasonality?

Today they do this in a spreadsheet that pulls a naive moving average per store-family. They have no view of holiday effects, promo lift, or which store-family pairs are about to break their service-level target.

## Problem

Planning 1–2 week orders across 54 stores × 33 families = 1,782 store-family series, with weekly seasonality, payday cycles, mobile holidays (Ecuador national + regional + local), and promotional uplift, is too much for spreadsheet baselines. Underestimating demand causes stockouts and lost sales; overestimating causes spoilage in fresh categories and tied-up working capital.

## Decisions the user makes with this system

1. **What and how much to order** for each (store, family) over the next 1–2 weeks.
2. **Which exceptions to escalate first** — pairs at high stockout risk or with large week-over-week shifts.
3. **Whether a planned promotion will overload supply** — by simulating its lift before committing.
4. **How conservative to be on safety stock** for each product family by setting a service-level target.

## System inputs

| source | description |
|---|---|
| `train.csv` | Daily sales per (store, family), 2013-01-01 → 2017-08-15 |
| `stores.csv` | Store master: city, state, type, cluster |
| `oil.csv` | Daily WTI oil price (Ecuadorian economic indicator) |
| `holidays_events.csv` | National / regional / local holidays + transferred semantics |
| `transactions.csv` | Daily transaction counts per store |
| Per-row promo flags | `onpromotion` count per (store, family, day) |
| **User-supplied (simulated)** | `on_hand_inventory`, `lead_time_days`, `safety_stock_target`, `service_level` |

## System outputs

1. **Forecast** — 16-day per-(store, family) sales forecast (point estimate, with residual-std uncertainty proxy).
2. **Replenishment recommendation** — `recommended_order = max(0, forecast_demand_over_lead_time + safety_stock − on_hand − on_order)`. Implemented in [`forecastops.business.replenishment.recommend_orders`](../src/forecastops/business/replenishment.py).
3. **Scenario comparison** — baseline vs. user-modified (promo intensity, demand uplift, holiday sensitivity, oil/traffic stress, service level). Implemented in [`forecastops.business.scenarios.apply_scenario`](../src/forecastops/business/scenarios.py).
4. **Exception queue** — store-family pairs ranked by stockout risk, forecast uncertainty, week-over-week change, or expected demand magnitude. Implemented in [`forecastops.business.exceptions.prioritize`](../src/forecastops/business/exceptions.py).

## KPIs the system aims to improve

Operationally:
- **Stockout rate** (%, simulated against the 16-day backtest).
- **Overstock days** (days of cover above target).
- **Forecast bias** (mean signed error, log-scale, per family).
- **Planner time-to-decision** (qualitative — "from spreadsheet morning to dashboard glance").

ML-quality (real, measurable):
- **RMSLE on a 16-day held-out window**. Currently **0.39968** on the Kaggle public LB (top public ≈ 0.37). CV mean RMSLE 0.3920 across three rolling 16-day folds.

## Limitations & assumptions (read this section)

This is a **forecasting + decision-support prototype**, not an ERP integration. Several pieces of the business layer are explicitly **simulated from configurable assumptions**, not learned from real ground truth:

- **No real inventory data.** The Kaggle dataset has no `on_hand_inventory`, `on_order`, or stockout labels. The user supplies these via the UI (or uploads a small inventory snapshot CSV) and the system trusts what it's given.
- **No real cost / margin / supplier data.** Cost-of-stockout vs. cost-of-overstock cannot be directly optimised. Service level is a user-set knob, not a learned trade-off.
- **Replenishment formula is a fixed rule, not an optimised policy.** The lead-time + safety-stock + on-hand formula is the standard inventory equation, applied per-pair. No multi-echelon optimisation, no joint replenishment, no shelf-life constraints.
- **No real-time scoring.** All forecasts are batch — the daily/weekly Prefect schedule (Phase 5) re-trains and re-scores. There is no per-request inference path.
- **Granularity is product-family, not SKU.** The Kaggle data is family-level; per-SKU forecasting requires a different dataset.
- **Promo lift is implicit, not modelled separately.** The `onpromotion` flag enters as a feature; we do not estimate a promo elasticity per family.

These limitations are **deliberate scope choices**, not bugs. They make the project finishable and demoable in 6 weeks. The roadmap (Phases 3–5) closes some of these gaps (scenario simulator gives the user explicit knobs over promo intensity, holiday sensitivity, oil stress) but real ERP integration is out of scope for v1.

## Out of scope (for v1)

- Multi-echelon inventory (warehouse → store).
- Supplier-side optimisation (joint replenishment, MOQ, lead-time variability).
- Real-time scoring or per-request inference API.
- Per-SKU (sub-family) granularity.
- Learned service-level / cost trade-offs.
- Cannibalisation between families ("if I put BREAD on promo, do MAGAZINES drop?").

## Success criteria for v1 (Phases 1–5 cumulative)

- Forecast LB RMSLE ≤ 0.40 on the Kaggle horizon. **Met (0.39968).**
- A demand planner unfamiliar with the codebase can, in <2 minutes, generate a forecast for a chosen (store, family), see drivers, plug in inventory, and read out a recommended order.
- Models train and score reproducibly via a single CLI command from a frozen config; predictions are bit-identical run-to-run for a given seed set.
- Scheduled retraining + monitoring runs autonomously and writes diff reports when input distributions or forecast accuracy drift.
