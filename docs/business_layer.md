# Business layer

The business layer turns the forecast into **decisions**. Three capabilities, all callable from Python, the CLI, and the FastAPI surface.

## A. Replenishment recommendation

Standard inventory equation, applied per (store, family):

```
z                      = norm.ppf(service_level)
forecast_lead_demand   = sum(forecast over the next lead_time_days)
safety_stock           = z · sqrt(lead_time_days) · demand_std
recommended_order      = max(0, forecast_lead_demand + safety_stock − on_hand − on_order)
```

`demand_std` comes from `forecastops.business.uncertainty.estimate_demand_std` — per-pair standard deviation of forecast residuals on the last 16 days of training. Cached to `<bundle_dir>/demand_std.parquet`.

Each row in the output `OrderPlan` carries a `reason_code` ∈ `{order, sufficient_stock, structural_zero}`. Pairs flagged structurally-zero by the postprocessing rule (no positive sales in the trailing 60 days of train) are forced to `recommended=0` regardless of inventory.

CLI: `forecastops replenish --model-dir DIR --inventory inventory.csv --output orders.csv`. If `--inventory` is omitted, the CLI uses `data/sample_inventory.csv` (auto-generated from history).

API: `POST /replenish` with body `{"inventory": [...rows], "lead_time_days": 3, "service_level": 0.95}`.

## B. Scenario simulator

Two execution paths:

| knob | path | what it does |
|---|---|---|
| `promo_intensity` | re-inference | multiplies `onpromotion`, `promo_lag_*`, `promo_lead_*`, `promo_roll_*`, `store_day_promo_count` and re-runs `predict()` |
| `oil_stress` | re-inference | multiplies `dcoilwtico`, `oil_7d`, `oil_30d` and re-runs `predict()` |
| `demand_uplift` | post-hoc | multiplies the baseline forecast vector |
| `holiday_sensitivity` | post-hoc | multiplies forecast on rows where `is_holiday==1` |
| `service_level` | – | only affects replenishment, never the forecast |

Three demo presets ship in `configs/scenarios/`: `black_friday.yaml` (promo×2 + uplift×1.1), `easter_week.yaml` (holiday×1.3), `oil_shock.yaml` (oil×0.7).

CLI: `forecastops scenario --model-dir DIR --params configs/scenarios/black_friday.yaml --output scenario.csv`. Output is a long frame with `baseline`, `scenario`, `delta` columns.

API: `POST /scenario` with body matching `Scenario`. Response is `{summary: {baseline_total, scenario_total, delta_pct}, daily_baseline: [...], daily_scenario: [...]}`.

## C. Exception prioritization

Four rank-percentile signals (`score_volume`, `score_uncertainty`, `score_wow_change`, `score_stockout_risk`) combined into a composite `priority`. Stockout risk is not rank-pct because it's already a probability:

```
P(stockout)  =  1 − Φ((on_hand + on_order − μ_lead) / (σ × √lead))
```

Default weights `[0.2, 0.2, 0.2, 0.4]` favour stockout risk (the most actionable signal). Each output row carries `top_reason` — the label of the highest-contributing component, useful as a UI badge.

CLI: `forecastops exceptions --model-dir DIR --inventory inventory.csv --top 50 --output exceptions.csv`.

API: `POST /exceptions` with body `{"inventory": [...], "top": 50, "weight_*": ...}`.

## Limitations

These are deliberate, restated from the PRD:

- **No real inventory data.** The Kaggle dataset has no on-hand, on-order, cost, or supplier fields. The synthetic snapshot is plausible but not real.
- **Replenishment is a per-pair rule, not a policy.** No multi-echelon optimisation, joint replenishment, MOQ, or shelf-life constraints.
- **Uncertainty proxy is Gaussian residuals.** A real quantile head (LightGBM `objective=quantile`) would be more honest but doubles training time.
- **Promo lift is implicit.** `onpromotion` enters as a feature; we do not estimate a promo elasticity per family.

These choices keep the project finishable and demoable. The roadmap (Phases 4–5) closes some — Streamlit pages give the user explicit control over inputs; MLflow/Prefect handle scheduled retrains and drift monitoring — but real ERP integration stays out of scope for v1.
