"""Cross-validation runner. Extracts the per-fold logic that used to live in
``main.ipynb`` cell 5 + 6 into a standalone, configurable function."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from forecastops.config import Config
from forecastops.data.loader import load_data_cached
from forecastops.evaluate.folds import Fold, make_rolling_folds
from forecastops.evaluate.metrics import rmsle
from forecastops.features.pipeline import CATEGORICAL_COLUMNS, preprocess


log = logging.getLogger(__name__)

DROP_COLS = ["id", "date", "sales"]


@dataclass
class FoldResult:
    fold: Fold
    best_iters: dict[str, int]      # {"lgb_log": .., "lgb_tweedie": .., "xgb_log": ..}
    rmsle: dict[str, float]
    preds: dict[str, np.ndarray]    # raw-scale predictions on the val window
    truth: np.ndarray               # raw sales for the val window


@dataclass
class CvResult:
    folds: list[FoldResult]
    feature_names: list[str]
    categorical_features: list[str]

    @property
    def truth(self) -> np.ndarray:
        return np.concatenate([f.truth for f in self.folds])

    def stacked(self, key: str) -> np.ndarray:
        return np.concatenate([f.preds[key] for f in self.folds])

    def mean_best_iter(self, key: str) -> float:
        return float(np.mean([f.best_iters[key] for f in self.folds]))


def _split_xy(df: pd.DataFrame, *, log_target: bool) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y_raw = df["sales"].astype(float)
    y_log = np.log1p(y_raw)
    return X, (y_log if log_target else y_raw), y_raw


def _rmsle_feval_raw(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
    labels = dataset.get_label()
    p = np.clip(preds, 0, None)
    return "rmsle", float(np.sqrt(np.mean((np.log1p(p) - np.log1p(labels)) ** 2))), False


def _features_dict(cfg: Config) -> dict[str, Any]:
    f = cfg.features
    return {
        "payday_days": f.payday_days_of_month,
        "earthquake_window": f.earthquake_window,
    }


def _preprocess_for_fold(cfg: Config, val_cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_data_cached(cfg.paths.data_dir)
    return preprocess(val_cutoff=val_cutoff, raw=raw, **_features_dict(cfg))


def run_fold(cfg: Config, fold: Fold) -> FoldResult:
    """Train all three model heads on this fold's train/val split with early
    stopping; return the per-model best_iter and RMSLE."""
    log.info("Fold train≤%s val %s→%s", fold.train_end.date(), fold.val_start.date(), fold.val_end.date())

    train_df, _ = _preprocess_for_fold(cfg, fold.val_start)
    tr = train_df[train_df["date"] <= fold.train_end]
    va = train_df[(train_df["date"] >= fold.val_start) & (train_df["date"] <= fold.val_end)]

    X_tr, y_tr_log, y_tr_raw = _split_xy(tr, log_target=True)
    X_va, y_va_log, y_va_raw = _split_xy(va, log_target=True)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in X_tr.columns]

    seed = cfg.seeds[0]

    # ---- LGBM log target ---------------------------------------------------
    lgb_log_params = {
        **cfg.models.lgb_log.params,
        "objective": "regression",
        "metric": "rmse",
        "verbose": -1,
        "seed": seed,
    }
    ds_tr = lgb.Dataset(X_tr, y_tr_log, categorical_feature=cat_cols)
    ds_va = lgb.Dataset(X_va, y_va_log, reference=ds_tr, categorical_feature=cat_cols)
    m_lgb_log = lgb.train(
        lgb_log_params, ds_tr,
        num_boost_round=cfg.models.lgb_log.num_boost_round,
        valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(cfg.models.lgb_log.early_stopping_rounds), lgb.log_evaluation(0)],
    )
    p_lgb_log = np.clip(np.expm1(m_lgb_log.predict(X_va, num_iteration=m_lgb_log.best_iteration)), 0, None)

    # ---- LGBM Tweedie raw target ------------------------------------------
    lgb_tw_params = {
        **cfg.models.lgb_tweedie.params,
        "objective": "tweedie",
        "metric": "None",
        "verbose": -1,
        "seed": seed,
    }
    ds_tr_t = lgb.Dataset(X_tr, y_tr_raw, categorical_feature=cat_cols)
    ds_va_t = lgb.Dataset(X_va, y_va_raw, reference=ds_tr_t, categorical_feature=cat_cols)
    m_lgb_tw = lgb.train(
        lgb_tw_params, ds_tr_t,
        num_boost_round=cfg.models.lgb_tweedie.num_boost_round,
        valid_sets=[ds_va_t],
        feval=_rmsle_feval_raw,
        callbacks=[lgb.early_stopping(cfg.models.lgb_tweedie.early_stopping_rounds), lgb.log_evaluation(0)],
    )
    p_lgb_tw = np.clip(m_lgb_tw.predict(X_va, num_iteration=m_lgb_tw.best_iteration), 0, None)

    # ---- XGB log target ----------------------------------------------------
    xgb_params = {
        **cfg.models.xgb_log.params,
        "n_estimators": cfg.models.xgb_log.num_boost_round,
        "early_stopping_rounds": cfg.models.xgb_log.early_stopping_rounds,
        "enable_categorical": True,
        "eval_metric": "rmse",
        "verbosity": 0,
    }
    m_xgb = xgb.XGBRegressor(**xgb_params, random_state=seed)
    m_xgb.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)
    p_xgb = np.clip(np.expm1(m_xgb.predict(X_va)), 0, None)

    best_iters = {
        "lgb_log": int(m_lgb_log.best_iteration),
        "lgb_tweedie": int(m_lgb_tw.best_iteration),
        "xgb_log": int(m_xgb.best_iteration) + 1,
    }
    truth = y_va_raw.values
    fold_rmsle = {
        "lgb_log": rmsle(truth, p_lgb_log),
        "lgb_tweedie": rmsle(truth, p_lgb_tw),
        "xgb_log": rmsle(truth, p_xgb),
    }
    log.info("  best_iter=%s  rmsle=%s", best_iters, {k: round(v, 4) for k, v in fold_rmsle.items()})

    return FoldResult(
        fold=fold,
        best_iters=best_iters,
        rmsle=fold_rmsle,
        preds={"lgb_log": p_lgb_log, "lgb_tweedie": p_lgb_tw, "xgb_log": p_xgb},
        truth=truth,
    )


def run_cv(cfg: Config) -> CvResult:
    """Run all configured folds. Returns a CvResult with concatenated truths
    and per-model preds across folds."""
    folds = make_rolling_folds(
        train_max_date=pd.Timestamp("2017-08-15"),
        fold_ends=cfg.cv.fold_ends,
        horizon_days=cfg.horizon_days,
    )

    # Touch preprocess once to capture feature names + categorical features.
    train_df, _ = _preprocess_for_fold(cfg, folds[0].val_start)
    feature_names = [c for c in train_df.columns if c not in DROP_COLS]
    cat_features = [c for c in CATEGORICAL_COLUMNS if c in feature_names]

    fold_results = [run_fold(cfg, f) for f in folds]
    return CvResult(folds=fold_results, feature_names=feature_names, categorical_features=cat_features)
