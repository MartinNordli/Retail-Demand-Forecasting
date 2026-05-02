# Store Sales — Time Series Forecasting

Solution for the Kaggle [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) competition. The task is to predict daily sales for **33 product families** at **54 Corporación Favorita grocery stores in Ecuador** over a 16-day horizon (2017-08-16 → 2017-08-31), given history back to 2013-01-01.

The metric is **RMSLE** — Root Mean Squared Logarithmic Error — which equally weights percentage errors across products of vastly different sales magnitudes.

## Result

**Public LB RMSLE: 0.39968** (CV: 0.3920 across three rolling 16-day folds).

Top public-LB scores cluster around 0.37; this solution lands in the 0.40 regime with a single LightGBM/XGBoost ensemble — no Prophet, no neural nets, no per-family models.

![Sales history with backtest window highlighted](outputs/00_history.png)

## Approach in one paragraph

A two-model gradient-boosted ensemble (LightGBM on `log1p(sales)` + XGBoost on `log1p(sales)`, weighted 0.90 / 0.10), trained on a feature matrix that combines lagged sales, lagged/leading promotions, store-day promo intensity, locale-aware holiday flags, out-of-fold historical means, and special-event flags (earthquake window, store-was-closed, days-since-store-open). Categoricals stay as `category` dtype so both libraries can use native categorical splits. The number of boosting rounds is chosen by averaging the early-stopping iteration over **three rolling 16-day CV folds** (one of them in August to track back-to-school seasonality), then inflated by 1.1× and used for a full retrain on all data with **5-seed bagging**.

## Pipeline

```
data/                  →  data_processing.preprocess(val_cutoff=...)
                              uses feature_engineering.build_*  builders
                              returns (train, test)  with category dtypes

3-fold rolling CV      →  evaluate.make_rolling_folds(...)
                              fold ends 2017-08-15, 2017-07-31, 2017-07-15
                              each model is early-stopped per fold

ensemble weight tune   →  grid-search (a,b,c) ∈ [0,1]³, sum=1
                              chose 0.90 lgb_log + 0.00 lgb_tweedie + 0.10 xgb_log

full retrain           →  num_boost_round = round(mean(best_iter) × 1.1)
                              5-seed bag for LGBM-log and XGB-log

post-processing        →  force pred=0 for (store,family) pairs that had
                              zero sales every day in the trailing 60 days
                              of train; clip negatives.
```

## Code layout

| file | purpose |
|---|---|
| `data_processing.py` | `load_data()`, `preprocess(val_cutoff=…)` — orchestrates feature builders and merges |
| `feature_engineering.py` | All feature builders (sales lags, promo, holidays, OOF means, special-event flags, store-day promo count, store age, zero-streak) |
| `evaluate.py` | RMSLE, rolling-fold splitter, `cv_best_iter` helper |
| `main.ipynb` | Thin orchestration notebook: load → CV → retrain → ensemble → submit |
| `scripts/make_plots.py` | Generates the figures shown in this README |

Run the full pipeline:
```bash
jupyter nbconvert --to notebook --execute main.ipynb \
  --output main_executed.ipynb --ExecutePreprocessor.timeout=43200
```

Regenerate the plots:
```bash
python scripts/make_plots.py
```

## Features

### Sales lags (horizon-safe)

The competition's 16-day horizon means a 7-day lag of the last test day reaches *into* the test window itself, where actual sales are unknown. Many beginner pipelines silently fill these gaps with zeros — the model then reads "this product hasn't sold in a week" for half the test horizon. We avoid this entirely by using **lags ≥ 16 days only**: `sales_lag_{16,21,28,35,56}` plus `sales_roll_mean_s16_w7`, `sales_roll_mean_s16_w28`, and matching std rollings. Every lookup lands in known train history; weekly seasonality survives because sales 16 days ago is on the same weekday as today.

### Promotions

`onpromotion_lag_{7,14,28}`, `onpromotion_lead_{1,7}` (test promos are observable, so leads are legal), `onpromotion_roll_{7,28}`, plus a store-day total `store_day_promo_count` summed across all 33 families. The store-wide total captures situations where the whole store is on promotion in a way that family-level flags do not.

### Holidays — locale-aware with transferred semantics

Holidays are first mapped to the stores they actually apply to:
- `National` → all stores
- `Regional` → stores whose `state` matches the holiday's `locale_name`
- `Local` → stores whose `city` matches the holiday's `locale_name`

`transferred=True` rows are *not* active (the holiday was moved to a different date), but `Transfer`-type rows naming the actual observed date *are*. `Bridge` and `Additional` add to the holiday flag; `Work Day` is recorded as `is_workday_override` (cancels the weekend-rest assumption). The output also carries `days_to_holiday`, `days_since_holiday`, and `is_holiday_eve`.

### Out-of-fold historical means

For each fold, sales means are computed using only rows with `date < val_cutoff`:
- `sf_dow_mean` — store × family × day-of-week
- `sf_month_mean` — store × family × month
- `family_month_mean` — family × month (cold-start fallback)

### Special-event flags

- `is_earthquake_window` — date ∈ [2016-04-16, 2016-05-15]; this is the "Terremoto Manabí" donation-driven sales spike.
- `store_was_closed` — 1 if the entire store had zero sales that day in train (catches isolated outages).
- `days_since_store_open` — handles late-opening stores (notably store 52, opened April 2017).
- `family_zero_streak_30` — count of zero-sales days in the trailing 30 days for that store-family.

### Calendar

`day_of_week`, `month`, `day_of_year`, `is_payday` (15th, 16th, 30th, 31st, 1st), `days_since_start`, plus oil features `dcoilwtico`, `oil_7d`, `oil_30d`, `oil_momentum` (gap-filled & rolling-averaged from `oil.csv`).

## Validation strategy

Three rolling 16-day folds, each with its own early-stopping pass:

| fold | val window | LGBM-log | XGB-log | LGBM-Tweedie |
|---|---|---|---|---|
| 1 | 2017-07-31 → 2017-08-15 | **0.4038** | 0.4089 | 0.4754 |
| 2 | 2017-07-16 → 2017-07-31 | 0.3900 | 0.3928 | 0.4010 |
| 3 | 2017-06-30 → 2017-07-15 | 0.3818 | 0.3829 | 0.4567 |

Fold 1 is intentionally placed in August so back-to-school seasonality (a major contributor to test-period error) is represented in the CV signal. Fold 1 is consistently 0.01–0.02 RMSLE harder than the others.

The weighted ensemble's CV RMSLE is **0.3920**; LB came in at **0.39968**, a tight 0.01 gap.

The Tweedie head is kept in the codebase but receives weight 0 — even with `tweedie_variance_power=1.2` and a custom RMSLE eval driving early stopping, it lags LGBM-log by 0.01–0.07 across folds. We keep it in case future feature additions change that.

## Visualizations

### Daily total sales — held-out backtest

A single-fold backtest on the last 16 days of training (2017-07-31 → 2017-08-15, identical to CV fold 1) shows the model tracking total daily sales with the right shape — weekly cycle visible, payday and weekend effects in the right places. RMSLE on this window is 0.4009.

![Daily predicted vs actual](outputs/01_daily_predicted_vs_actual.png)

### RMSLE per product family

Some families are intrinsically harder than others. `BOOKS`, `BABY CARE`, and `HOME APPLIANCES` are sparse-selling and noisy; `GROCERY I` and `BEVERAGES` carry most of the volume but are also more predictable. The dashed line is the overall RMSLE.

![Per-family RMSLE](outputs/02_per_family_rmsle.png)

### Predicted vs actual on log-scale

For every non-zero `(store, family, date)` row in the backtest. A perfect model would lie on the red diagonal. The cloud is tightly centered along the diagonal across four orders of magnitude — no systematic over- or under-prediction at any scale.

![Predicted vs actual](outputs/03_scatter_log1p.png)

### Per-store mean log-residual

Mean of `log1p(pred) − log1p(actual)` per store on the backtest window. Stores above zero are over-predicted on average, below zero under-predicted. The chart is the diagnostic to look at when investigating LB-vs-CV gaps — a store with a consistent positive or negative bias is a candidate for store-specific feature work.

![Per-store residual](outputs/04_per_store_residual.png)

## Hyperparameters

```python
LGB_LOG_PARAMS = {
    'objective': 'regression', 'metric': 'rmse',
    'learning_rate': 0.015,
    'num_leaves': 127, 'min_child_samples': 50,
    'subsample': 0.8, 'subsample_freq': 1, 'colsample_bytree': 0.8,
    'reg_alpha': 0.1, 'reg_lambda': 0.1, 'verbose': -1,
}
XGB_PARAMS = {
    'n_estimators': 12000, 'learning_rate': 0.015, 'max_depth': 8,
    'subsample': 0.8, 'colsample_bytree': 0.8,
    'reg_alpha': 0.1, 'reg_lambda': 0.1,
    'tree_method': 'hist', 'enable_categorical': True,
    'eval_metric': 'rmse', 'early_stopping_rounds': 150,
}
SEEDS = [11, 23, 47, 91, 137]   # for retrain-time bagging
```

Both models use a `num_boost_round` of `round(mean(fold_best_iter) × 1.1)` from the CV pass.

## Score history

| version | description | CV RMSLE | LB RMSLE |
|---|---|---|---|
| v0 | baseline LGBM+XGB ensemble (one-hots, broken lag features, 15-day val) | ~0.388 | 0.44 |
| v1 | leakage-fixed lags, native categoricals, 3-fold CV (June/July only), Tweedie head | 0.3837 | 0.40992 |
| v2 | + lower LR, 5-seed bag, store-day promo count, days-since-store-open, custom RMSLE feval for Tweedie, August fold | 0.3920 | **0.39968** |

The v0 → v1 jump came mostly from one bug fix: the original lag pipeline silently zeroed out lag features for half the test rows. The v1 → v2 jump is genuine modelling work (lower LR + bagging) plus better-aligned validation (the August fold).

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the kaggle data in data/  (train.csv, test.csv, stores.csv,
# oil.csv, holidays_events.csv, transactions.csv)
jupyter nbconvert --to notebook --execute main.ipynb \
  --output main_executed.ipynb --ExecutePreprocessor.timeout=43200
# submission.csv is written to the project root.
```

Runtime on a single 2024-era laptop: ~5 hours for the full CV + 5-seed bagged retrain.
