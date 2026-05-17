# ForecastOps for Retail

> **A production-style retail demand-planning platform built around a strong forecasting engine.**

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen.svg)
![Status](https://img.shields.io/badge/phase-4%2F5-blue.svg)

ForecastOps for Retail turns 4.5 years of grocery-chain sales history into a 15-day decision-support pipeline: per-(store, family) forecasts, structural exception flags, replenishment recommendations, and scenario simulations. The Kaggle [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) dataset (54 Ecuadorian Corporación Favorita stores × 33 product families) is used as a stand-in for a mid-size grocery chain's history.

The PRD lives in [`docs/PRD.md`](docs/PRD.md); the architecture sketch in [`docs/architecture.md`](docs/architecture.md).

## Status

| phase | scope | status |
| --- | --- | --- |
| 1 | Product design — PRD, naming, scope, limitations | ✅ |
| 2 | Forecasting engine + data/training pipeline + CLI + tests + saved model artefacts | ✅ |
| 3 | Business layer (replenishment, scenario simulator, exception queue) + FastAPI | ✅ |
| 4 | Streamlit user app (Forecast Explorer / Planner / Scenario / Risk pages) | ✅ |
| 5 | MLOps (MLflow, Prefect, Evidently, Docker) | roadmap |

This README documents Phases 1–4.

## Result

**0.39968 public LB RMSLE** (CV: 0.3920 across three rolling 16-day folds). Top public LB ≈ 0.37.

| version | description | CV RMSLE | LB RMSLE |
| --- | --- | --- | --- |
| v0 | LGBM+XGB ensemble, broken lag features, 15-day val | ~0.388 | 0.44 |
| v1 | leakage-fixed lags, native categoricals, 3-fold CV (June/July only), Tweedie head | 0.3837 | 0.40992 |
| v2 | + lower LR, 5-seed bag, store-day promo count, days-since-store-open, custom RMSLE feval for Tweedie, August fold | 0.3920 | **0.39968** |

The v0 → v1 jump came mostly from one bug fix in the lag pipeline. v1 → v2 came from lower learning rate, 5-seed bagging, and a CV fold positioned in August.

![Sales history with backtest window highlighted](outputs/00_history.png)

**ML highlights** (full detail in [Features](#features)): horizon-safe lags (≥16 days only, so 16-day forecasts never reach into unknown test sales while weekly seasonality survives); locale-aware holidays with correct `transferred`/`Transfer` semantics; out-of-fold historical means; explicit special-event flags (2016 earthquake window, store-open dates, family zero-streaks).

## How to run

```bash
# install (Python ≥ 3.11)
python -m venv .venv && source .venv/bin/activate
pip install -e .

# place Kaggle data in data/  (train.csv, test.csv, stores.csv, oil.csv, holidays_events.csv, transactions.csv)

# --- Phase 2: training & inference ---
# full pipeline: CV → tune ensemble weights → 5-seed bagged retrain → save model bundle
forecastops train    --config configs/default.yaml --output-dir models/v2/

# predict from a saved bundle
forecastops predict  --model-dir models/v2/ --output submission.csv

# single-fold backtest with RMSLE breakdown per model head
forecastops evaluate --config configs/default.yaml

# --- Phase 3: business layer ---
# per-pair recommended order quantity (uses synthetic inventory if --inventory omitted)
forecastops replenish  --model-dir models/v2/ --output orders.csv

# what-if forecast (Black Friday: promo×2.0 + demand×1.1)
forecastops scenario   --model-dir models/v2/ --params configs/scenarios/black_friday.yaml --output scenario.csv

# top-50 store-family pairs ranked by composite stockout risk
forecastops exceptions --model-dir models/v2/ --top 50 --output exceptions.csv

# expose the business layer over HTTP
forecastops serve      --model-dir models/v2/ --port 8000
# then:
curl -s 'http://127.0.0.1:8000/forecast?store_nbr=1&family=GROCERY%20I'
curl -s -X POST http://127.0.0.1:8000/scenario \
     -H 'Content-Type: application/json' \
     -d '{"name":"uplift","demand_uplift":1.2}'

# --- Phase 4: demand-planner dashboard ---
# in one terminal, run the API:
forecastops serve      --model-dir models/v2/ --port 8000
# in another, run the Streamlit app (defaults to http://127.0.0.1:8000):
forecastops dashboard  --port 8501
# override the API URL via env var:
FORECASTOPS_API_URL=http://api.internal:8000 forecastops dashboard

# --- maintenance ---
pytest -q                               # 22 tests, ~6 min on cold cache
python scripts/make_plots.py            # regenerate the figures in outputs/
```

A small `configs/test_small.yaml` config overrides rounds and seeds for fast smoke runs.

## Code layout

```
src/forecastops/        # production code (installed via `pip install -e .`)
├── config.py           # YAML → dataclass
├── cli.py              # `forecastops` console script (train | predict | evaluate | replenish | scenario | exceptions | serve)
├── data/loader.py      # cached CSV loading
├── features/
│   ├── builders.py     # all feature builders (sales lags, promo, holidays, OOF means, special-event flags)
│   └── pipeline.py     # preprocess() — load + assemble + categorical alignment
├── training/
│   ├── cv.py           # run_fold, run_cv → CvResult
│   ├── weights.py      # grid-search ensemble weights → WeightTriple
│   ├── retrain.py      # full retrain with 5-seed bagging → ModelBundle
│   └── bundle.py       # ModelBundle.save / .load
├── inference/
│   ├── predict.py      # bag → ensemble → clip
│   └── postprocess.py  # structural-zero rule
├── evaluate/           # rmsle, rolling-fold splitter
├── business/
│   ├── uncertainty.py  # estimate_demand_std (cached per bundle)
│   ├── inventory.py    # InventorySnapshot (load + synthesize)
│   ├── replenishment.py# recommend_orders → OrderPlan
│   ├── scenarios.py    # Scenario, apply_scenario
│   └── exceptions.py   # prioritize → ExceptionTable
└── api/
    ├── app.py          # create_app(bundle_dir, data_dir)
    ├── schemas.py      # Pydantic v2 request/response models
    └── routes.py       # /healthz, /forecast, /replenish, /scenario, /exceptions

configs/                # default.yaml + business.yaml + test_small.yaml + scenarios/*.yaml
docs/                   # PRD.md, architecture.md, business_layer.md
notebooks/              # main.ipynb (orchestration demo), eda.ipynb (exploratory)
scripts/make_plots.py   # regenerate the figures in outputs/
tests/                  # pytest, 22 tests
data_processing.py, feature_engineering.py, evaluate.py
                        # legacy import shims, re-exporting from forecastops.*
```

## Business layer

A demand planner consumes three things from the system: a **replenishment plan**, a **what-if scenario**, and an **exception queue**. All three are pure functions in `src/forecastops/business/`, exposed identically over the CLI and a small FastAPI surface. Full math + limitations in [`docs/business_layer.md`](docs/business_layer.md).

**Replenishment.** Standard inventory equation per (store, family): `recommended = max(0, forecast_lead_time_demand + safety_stock − on_hand − on_order)`, with `safety_stock = z(service_level) · √lead · σ_residual`. Pairs flagged by the structural-zero rule are forced to 0 regardless of inventory. Output rows carry a `reason_code` ∈ `{order, sufficient_stock, structural_zero}`.

**Scenarios.** Two execution paths: knobs that *the model was trained on* (`promo_intensity`, `oil_stress`) take the **re-inference** path — mutate the feature matrix and re-run `predict()`. Knobs that are user-side adjustments (`demand_uplift`, `holiday_sensitivity`) take the **post-hoc multiplier** path. The split is intentional: it keeps the simulator honest about the model.

**Exceptions.** Composite priority across four signals: total forecast volume, residual-std uncertainty, week-over-week change magnitude, and Gaussian stockout probability. Default weights `[0.2, 0.2, 0.2, 0.4]` favour stockout risk. Each row carries a `top_reason` label (the dominant component) so the queue is groupable in a UI.

The synthetic inventory snapshot in [`data/sample_inventory.csv`](data/sample_inventory.csv) is the demo default — `on_hand = 14 × mean(daily sales over the last 30 days)`. Real users replace it via `--inventory my_inventory.csv` or the API payload.

## Limitations & assumptions

The PRD ([`docs/PRD.md`](docs/PRD.md)) is the canonical source. Headline list:

- **No real inventory data.** Kaggle has no on-hand, on-order, cost, margin, supplier, or stockout fields. The synthetic snapshot is plausible but not real.
- **Replenishment is a per-pair rule, not a policy.** No multi-echelon, joint replenishment, MOQ, or shelf-life constraints.
- **Uncertainty proxy is Gaussian residuals.** A real quantile head would be more honest but doubles training time; deferred.
- **No real-time scoring.** Batch only.
- **Granularity is product-family, not SKU.**
- **Promo lift is implicit.** `onpromotion` enters as a feature; we don't estimate a per-family elasticity.
- **No auth on the API.** Single-tenant local demo; auth is a Phase 5 concern.

## Features

### Sales lags (horizon-safe)

The competition's 16-day horizon means a 7-day lag of the last test day reaches *into* the test window itself, where actual sales are unknown. We avoid this by using **lags ≥ 16 days only**: `sales_lag_{16,21,28,35,56}` plus shifted rolling means `sales_roll_mean_s16_w7`, `sales_roll_mean_s16_w28`, and matching std rollings. Every lookup lands in known train history; weekly seasonality survives because sales 16 days ago is on the same weekday as today.

### Promotions

`onpromotion_lag_{7,14,28}`, `onpromotion_lead_{1,7}` (test promos are observable, leads are legal), `onpromotion_roll_{7,28}`, plus a store-day total `store_day_promo_count` summed across all 33 families.

### Holidays — locale-aware with transferred semantics

Holidays are mapped to the stores they actually apply to:

- `National` → all stores
- `Regional` → stores whose `state` matches the holiday's `locale_name`
- `Local` → stores whose `city` matches the holiday's `locale_name`

`transferred=True` rows are *not* active (the holiday was moved); the matching `Transfer`-type row naming the actual observed date *is* active. `Bridge` and `Additional` add to `is_holiday`; `Work Day` is recorded as `is_workday_override`. Output also carries `days_to_holiday`, `days_since_holiday`, `is_holiday_eve`.

### Out-of-fold historical means

For each fold, sales means are computed using only rows with `date < val_cutoff`:

- `sf_dow_mean` — store × family × day-of-week
- `sf_month_mean` — store × family × month
- `family_month_mean` — family × month (cold-start fallback)

### Special-event flags

- `is_earthquake_window` — date ∈ [2016-04-16, 2016-05-15]; the "Terremoto Manabí" donation-driven sales spike.
- `store_was_closed` — 1 if the entire store had zero sales that day in train.
- `days_since_store_open` — handles late-opening stores (notably store 52, opened April 2017).
- `family_zero_streak_30` — count of zero-sales days in the trailing 30 days for that store-family.

### Calendar

`day_of_week`, `month`, `day_of_year`, `is_payday` (15th, 16th, 30th, 31st, 1st), `days_since_start`, plus oil features `dcoilwtico`, `oil_7d`, `oil_30d`, `oil_momentum`.

## Validation strategy

Three rolling 16-day folds with per-fold early stopping. One fold (val = 2017-07-31 → 2017-08-15) sits inside August so back-to-school seasonality is visible to the CV signal.

| fold | val window | LGBM-log | XGB-log | LGBM-Tweedie |
| --- | --- | --- | --- | --- |
| 1 | 2017-07-31 → 2017-08-15 | **0.4038** | 0.4089 | 0.4754 |
| 2 | 2017-07-16 → 2017-07-31 | 0.3900 | 0.3928 | 0.4010 |
| 3 | 2017-06-30 → 2017-07-15 | 0.3818 | 0.3829 | 0.4567 |

Pooled CV RMSLE 0.3920. Best ensemble weights chosen on CV: 0.90 LGBM-log + 0.00 LGBM-Tweedie + 0.10 XGB-log. The Tweedie head is kept in the codebase but currently receives weight 0; we keep it in case future feature additions change that.

## Visualizations

### Daily total sales — held-out backtest

A single-fold backtest on the last 16 days of training (2017-07-31 → 2017-08-15, identical to CV fold 1). RMSLE on this window is 0.4009.

![Daily predicted vs actual](outputs/01_daily_predicted_vs_actual.png)

### RMSLE per product family

`BOOKS`, `BABY CARE`, and `HOME APPLIANCES` are sparse and noisy; `GROCERY I` and `BEVERAGES` carry most of the volume but are also more predictable.

![Per-family RMSLE](outputs/02_per_family_rmsle.png)

### Predicted vs actual (log1p)

![Predicted vs actual](outputs/03_scatter_log1p.png)

### Per-store mean log-residual

The diagnostic to look at when investigating LB-vs-CV gaps.

![Per-store residual](outputs/04_per_store_residual.png)

## Demand-planner dashboard (Phase 4)

A Streamlit multipage app consumes the FastAPI surface from Phase 3 over HTTP. Two terminals: one running `forecastops serve` (the API), one running `forecastops dashboard` (the UI). The dashboard reads the API URL from `FORECASTOPS_API_URL` (default `http://127.0.0.1:8000`).

Code lives in `streamlit_app/` (not part of the installed package — repo-only). `streamlit_app/lib/api_client.py` is the only HTTP boundary; the pages do no recomputation of forecasts.

### Home

Four KPI tiles (15-day total forecast, top risk score, last-run CV RMSLE from the saved bundle, open recommendations), a daily-total chart, a "Next priority" action panel showing the top-ranked store-family pair, and a tabbed replenishment table (Orders / Sufficient stock / Structural zero).

![Home — overview](docs/screenshots/Homepage.png)

### Forecast Explorer

Pick a `(store, family)` in the right action panel; the page shows the 15-day forecast curve (orange) with a 7-day rolling overlay (blue). The KPI strip surfaces total units, daily mean, peak day, and weekday/weekend split. Bottom tabs group the data by daily breakdown, weekday aggregations, and weekday-vs-weekend summary.

![Forecast Explorer — per-pair curve](docs/screenshots/ForecastExplorer.png)

### Replenishment Planner

Adjust lead time and service level in the right action panel; optionally upload a real inventory CSV. The histogram shows days-of-cover after order coloured by `reason_code` (orange = order, blue = sufficient, grey = structural zero). Bottom tabs split the full plan by reason_code with per-tab CSV download.

![Replenishment Planner — order plan](docs/screenshots/ReplenishmentPlanner.png)

### Scenario Simulator

Four what-if knobs (`promo_intensity`, `demand_uplift`, `holiday_sensitivity`, `oil_stress`) with three YAML presets (`black_friday`, `easter_week`, `oil_shock`). Submitting the form calls `/scenario` and overlays baseline (blue dotted) vs scenario (orange filled). KPIs report baseline total, scenario total, delta-percent, and scenario peak day.

![Scenario Simulator — baseline vs scenario](docs/screenshots/ScenarioSimulator.png)

### Risk & Exceptions

Top-N priority queue ranked by a composite score across four signals (volume, uncertainty, week-over-week change, stockout risk). Live-normalised weight sliders re-rank the queue in real time. The horizontal bar chart colours each pair by its dominant `top_reason`; bottom tabs group the queue by reason for drill-down.

![Risk & Exceptions — priority queue](docs/screenshots/RiskAndExceptions.png)

## Roadmap (Phase 5)

- **Phase 5 — MLOps.** MLflow tracking & model registry; Prefect schedules for daily retrain + scoring; Evidently drift reports on inputs and outputs; Docker image; auth on the API; structured logging.

See [`docs/architecture.md`](docs/architecture.md) for the 6-layer overview.