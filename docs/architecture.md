# Architecture

ForecastOps for Retail is a 6-layer system. The roadmap from `Ja.pdf` builds these layers across 5 phases. This document marks which layers exist today vs. on the roadmap.

```
┌─────────────────────────────────────────────────────────────────┐
│  6. MLOPS / OBSERVABILITY                                  [ ]  │
│     experiment tracking · scheduled runs · drift monitoring     │
│     MLflow · Prefect · Evidently                  (Phase 5)     │
├─────────────────────────────────────────────────────────────────┤
│  5. USER APP (Streamlit)                                   [x]  │
│     Forecast Explorer · Replenishment Planner ·                 │
│     Scenario Simulator · Risk & Exceptions       (Phase 4)      │
├─────────────────────────────────────────────────────────────────┤
│  4. BUSINESS LAYER                                         [x]  │
│     replenishment formula · scenario engine ·                   │
│     exception ranking                            (Phase 3)      │
├─────────────────────────────────────────────────────────────────┤
│  3. SERVING / API (FastAPI)                                [x]  │
│     /forecast · /scenario · /replenish · /exceptions            │
│                                                  (Phase 3)      │
├─────────────────────────────────────────────────────────────────┤
│  2. DATA + TRAINING PIPELINE                               [x]  │
│     load → validate → feature build → CV →                      │
│     ensemble retrain → save bundle → batch predict              │
│     `forecastops train` · `forecastops predict`  (Phase 2)      │
├─────────────────────────────────────────────────────────────────┤
│  1. FORECASTING ENGINE                                     [x]  │
│     LightGBM-log + LightGBM-Tweedie + XGBoost-log               │
│     5-seed bagging · structural-zero rule · 0.39968 LB          │
│                                                  (Phase 2)      │
└─────────────────────────────────────────────────────────────────┘

Legend:  [x] = built   [ ] = roadmap
```

## Phase status

| phase | scope | status |
|---|---|---|
| 1 | PRD, naming, scope, limitations | done |
| 2 | Forecasting engine + data/training pipeline + CLI + tests + saved model artefacts | done |
| 3 | Business layer (replenishment, scenario, exceptions) + FastAPI | done |
| 4 | Streamlit user app (4 pages) + Home dashboard | done |
| 5 | MLflow + Prefect + Evidently + Docker | roadmap |

## Data & control flow (Phase 2)

```
                ┌──────────────┐
                │  data/*.csv  │
                └──────┬───────┘
                       │ load_data
                       ▼
                ┌──────────────┐
                │ feature      │  build_sales_lag_features
                │ builders     │  build_promo_features
                │              │  build_holiday_features
                │              │  build_oof_means
                │              │  build_*_flags
                └──────┬───────┘
                       │ preprocess(val_cutoff)
                       ▼
            ┌──────────────────────┐
            │  3 rolling 16-day    │  fold_ends from config
            │  CV folds            │  → best_iter per model
            └──────────┬───────────┘
                       │ run_cv
                       ▼
            ┌──────────────────────┐
            │  ensemble weight     │  grid search (a,b,c) sum=1
            │  tuning              │  → (W_log, W_tw, W_xgb)
            └──────────┬───────────┘
                       │ tune_ensemble_weights
                       ▼
            ┌──────────────────────┐
            │  full retrain        │  5-seed bag for LGBM-log + XGB
            │                      │  single Tweedie head
            └──────────┬───────────┘
                       │ train_full → ModelBundle
                       ▼
                ┌─────────────┐         ┌─────────────────────┐
                │ models/v2/  │ ──────► │ predict             │
                │  *.txt/.json│         │  + structural zeros │
                │  bundle.json│         │  + clip negatives   │
                └─────────────┘         └──────────┬──────────┘
                                                   │
                                                   ▼
                                          submission.csv
```

`forecastops train` runs the top half (load → ModelBundle saved to disk).
`forecastops predict` runs the bottom half (load bundle → score test → write CSV).
`forecastops evaluate` runs a single fold and prints diagnostics.
