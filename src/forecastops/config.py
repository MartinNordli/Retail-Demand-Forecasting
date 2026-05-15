"""Configuration loader.

Single source of truth for the training/inference pipeline. Every other
module accepts a ``Config`` instance and never reads YAML or env vars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass(frozen=True)
class PathsCfg:
    data_dir: Path
    models_dir: Path
    outputs_dir: Path
    submission_path: Path


@dataclass(frozen=True)
class CvCfg:
    fold_ends: list[pd.Timestamp]
    best_iter_inflate: float


@dataclass(frozen=True)
class FeaturesCfg:
    sales_lags: list[int]
    sales_rolling_specs: list[tuple[int, int]]
    promo_lags: list[int]
    promo_leads: list[int]
    promo_rolling_windows: list[int]
    zero_streak_window: int
    earthquake_window: tuple[pd.Timestamp, pd.Timestamp]
    payday_days_of_month: tuple[int, ...]


@dataclass(frozen=True)
class ModelCfg:
    """Hyperparameters for one of the three model heads. Stored as a free-form
    dict because LGBM and XGB share most but not all keys."""
    params: dict[str, Any]
    num_boost_round: int
    early_stopping_rounds: int


@dataclass(frozen=True)
class ModelsCfg:
    lgb_log: ModelCfg
    lgb_tweedie: ModelCfg
    xgb_log: ModelCfg


@dataclass(frozen=True)
class PostprocessCfg:
    structural_zero_window_days: int


@dataclass(frozen=True)
class EnsembleCfg:
    weight_grid_step: float


@dataclass(frozen=True)
class PriorityWeightsCfg:
    volume: float = 0.2
    uncertainty: float = 0.2
    wow_change: float = 0.2
    stockout_risk: float = 0.4


@dataclass(frozen=True)
class BusinessCfg:
    service_level: float = 0.95
    lead_time_days_default: int = 3
    days_of_cover_default: int = 14
    structural_zero_window_days: int = 60
    priority_weights: PriorityWeightsCfg = field(default_factory=PriorityWeightsCfg)


@dataclass(frozen=True)
class Config:
    paths: PathsCfg
    horizon_days: int
    seeds: list[int]
    log_level: str
    cv: CvCfg
    features: FeaturesCfg
    models: ModelsCfg
    postprocess: PostprocessCfg
    ensemble: EnsembleCfg
    business: BusinessCfg = field(default_factory=BusinessCfg)
    raw: dict[str, Any] = field(default_factory=dict)


def _split_model_cfg(d: dict[str, Any]) -> ModelCfg:
    d = dict(d)
    nbr_keys = ("num_boost_round", "n_estimators")
    nbr = next((d.pop(k) for k in nbr_keys if k in d), None)
    if nbr is None:
        raise ValueError(f"model cfg missing num_boost_round / n_estimators: {d}")
    esr = d.pop("early_stopping_rounds")
    return ModelCfg(params=d, num_boost_round=int(nbr), early_stopping_rounds=int(esr))


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)

    p = raw["paths"]
    paths = PathsCfg(
        data_dir=Path(p["data_dir"]),
        models_dir=Path(p["models_dir"]),
        outputs_dir=Path(p["outputs_dir"]),
        submission_path=Path(p["submission_path"]),
    )

    cv = CvCfg(
        fold_ends=[pd.Timestamp(d) for d in raw["cv"]["fold_ends"]],
        best_iter_inflate=float(raw["cv"]["best_iter_inflate"]),
    )

    f = raw["features"]
    features = FeaturesCfg(
        sales_lags=list(f["sales_lags"]),
        sales_rolling_specs=[tuple(s) for s in f["sales_rolling_specs"]],
        promo_lags=list(f["promo_lags"]),
        promo_leads=list(f["promo_leads"]),
        promo_rolling_windows=list(f["promo_rolling_windows"]),
        zero_streak_window=int(f["zero_streak_window"]),
        earthquake_window=(pd.Timestamp(f["earthquake_window"][0]), pd.Timestamp(f["earthquake_window"][1])),
        payday_days_of_month=tuple(int(x) for x in f["payday_days_of_month"]),
    )

    models = ModelsCfg(
        lgb_log=_split_model_cfg(raw["models"]["lgb_log"]),
        lgb_tweedie=_split_model_cfg(raw["models"]["lgb_tweedie"]),
        xgb_log=_split_model_cfg(raw["models"]["xgb_log"]),
    )

    postprocess = PostprocessCfg(
        structural_zero_window_days=int(raw["postprocess"]["structural_zero_window_days"]),
    )

    ensemble = EnsembleCfg(
        weight_grid_step=float(raw["ensemble"]["weight_grid_step"]),
    )

    business = _load_business_cfg(raw.get("business"))

    return Config(
        paths=paths,
        horizon_days=int(raw["horizon_days"]),
        seeds=[int(s) for s in raw["seeds"]],
        log_level=str(raw.get("log_level", "INFO")),
        cv=cv,
        features=features,
        models=models,
        postprocess=postprocess,
        ensemble=ensemble,
        business=business,
        raw=raw,
    )


def _load_business_cfg(raw_block: dict[str, Any] | str | None) -> BusinessCfg:
    """``business:`` may be omitted (use defaults), a path-string referencing a
    YAML, or an inline dict."""
    if raw_block is None:
        return BusinessCfg()
    if isinstance(raw_block, str):
        with open(raw_block) as f:
            data = yaml.safe_load(f)
    else:
        data = raw_block
    weights_raw = data.get("priority_weights", {})
    return BusinessCfg(
        service_level=float(data.get("service_level", 0.95)),
        lead_time_days_default=int(data.get("lead_time_days_default", 3)),
        days_of_cover_default=int(data.get("days_of_cover_default", 14)),
        structural_zero_window_days=int(data.get("structural_zero_window_days", 60)),
        priority_weights=PriorityWeightsCfg(
            volume=float(weights_raw.get("volume", 0.2)),
            uncertainty=float(weights_raw.get("uncertainty", 0.2)),
            wow_change=float(weights_raw.get("wow_change", 0.2)),
            stockout_risk=float(weights_raw.get("stockout_risk", 0.4)),
        ),
    )
