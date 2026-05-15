"""Full retrain on all train data (no early stopping), with N-seed bagging on
the log-target heads. Extracted from ``main.ipynb`` cell 9."""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from forecastops.config import Config
from forecastops.data.loader import load_data_cached
from forecastops.evaluate.folds import Fold
from forecastops.features.pipeline import CATEGORICAL_COLUMNS, preprocess
from forecastops.training.bundle import ModelBundle
from forecastops.training.cv import DROP_COLS, CvResult
from forecastops.training.weights import WeightTriple


log = logging.getLogger(__name__)


def _features_dict(cfg: Config) -> dict:
    f = cfg.features
    return {"payday_days": f.payday_days_of_month, "earthquake_window": f.earthquake_window}


def _final_num_boost_rounds(cv: CvResult, inflate: float) -> dict[str, int]:
    return {
        "lgb_log":     int(round(cv.mean_best_iter("lgb_log") * inflate)),
        "lgb_tweedie": int(round(cv.mean_best_iter("lgb_tweedie") * inflate)),
        "xgb_log":     int(round(cv.mean_best_iter("xgb_log") * inflate)),
    }


def train_full(cfg: Config, cv: CvResult, weights: WeightTriple) -> ModelBundle:
    """Retrain LGBM-log (N seeds), LGBM-Tweedie (1 seed), XGB-log (N seeds) on
    all train data using ``round(mean(best_iter) × inflate)`` rounds."""
    raw = load_data_cached(cfg.paths.data_dir)
    train_df, _ = preprocess(raw=raw, **_features_dict(cfg))

    X_full = train_df.drop(columns=[c for c in DROP_COLS if c in train_df.columns])
    y_full_raw = train_df["sales"].astype(float)
    y_full_log = np.log1p(y_full_raw)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in X_full.columns]

    nbr = _final_num_boost_rounds(cv, cfg.cv.best_iter_inflate)
    log.info("Final num_boost_rounds: %s", nbr)

    # ---- LGBM log, N-seed bag ---------------------------------------------
    lgb_log_models: list[lgb.Booster] = []
    lgb_log_params_base = {
        **cfg.models.lgb_log.params,
        "objective": "regression",
        "metric": "rmse",
        "verbose": -1,
    }
    ds_full_log = lgb.Dataset(X_full, y_full_log, categorical_feature=cat_cols)
    for seed in cfg.seeds:
        log.info("LGBM-log seed=%d", seed)
        m = lgb.train(
            {**lgb_log_params_base, "seed": seed}, ds_full_log,
            num_boost_round=nbr["lgb_log"],
            callbacks=[lgb.log_evaluation(0)],
        )
        lgb_log_models.append(m)

    # ---- LGBM Tweedie, single seed ----------------------------------------
    lgb_tw_params = {
        **cfg.models.lgb_tweedie.params,
        "objective": "tweedie",
        "metric": "None",
        "verbose": -1,
        "seed": cfg.seeds[0],
    }
    ds_full_raw = lgb.Dataset(X_full, y_full_raw, categorical_feature=cat_cols)
    log.info("LGBM-tweedie seed=%d", cfg.seeds[0])
    m_lgb_tw = lgb.train(
        lgb_tw_params, ds_full_raw,
        num_boost_round=nbr["lgb_tweedie"],
        callbacks=[lgb.log_evaluation(0)],
    )

    # ---- XGB log, N-seed bag ----------------------------------------------
    xgb_models: list[xgb.XGBRegressor] = []
    xgb_params = {
        **cfg.models.xgb_log.params,
        "n_estimators": nbr["xgb_log"],
        "enable_categorical": True,
        "eval_metric": "rmse",
        "verbosity": 0,
    }
    for seed in cfg.seeds:
        log.info("XGB-log seed=%d", seed)
        m = xgb.XGBRegressor(**xgb_params, random_state=seed)
        m.fit(X_full, y_full_log, verbose=False)
        xgb_models.append(m)

    return ModelBundle(
        lgb_log=lgb_log_models,
        lgb_tweedie=m_lgb_tw,
        xgb_log=xgb_models,
        weights=weights,
        num_boost_rounds=nbr,
        feature_names=list(X_full.columns),
        categorical_features=cat_cols,
        seeds=list(cfg.seeds),
    )
