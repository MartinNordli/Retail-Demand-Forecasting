"""ModelBundle: save/load a trained ensemble (LGBM-log seeds + LGBM-Tweedie + XGB-log seeds + metadata)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import xgboost as xgb

from forecastops.training.weights import WeightTriple


log = logging.getLogger(__name__)


@dataclass
class BundleMetadata:
    weights: dict[str, float]
    num_boost_rounds: dict[str, int]
    feature_names: list[str]
    categorical_features: list[str]
    seeds: list[int]
    trained_at: str
    forecastops_version: str
    cv_rmsle: float | None = None


@dataclass
class ModelBundle:
    lgb_log: list[lgb.Booster]
    lgb_tweedie: lgb.Booster
    xgb_log: list[xgb.XGBRegressor]
    weights: WeightTriple
    num_boost_rounds: dict[str, int]
    feature_names: list[str]
    categorical_features: list[str]
    seeds: list[int]

    def save(self, dest: Path, *, cv_rmsle: float | None = None) -> None:
        from forecastops import __version__ as version

        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)

        for i, booster in enumerate(self.lgb_log):
            booster.save_model(str(dest / f"lgb_log_seed_{i}.txt"))
        self.lgb_tweedie.save_model(str(dest / "lgb_tweedie.txt"))
        for i, model in enumerate(self.xgb_log):
            model.save_model(str(dest / f"xgb_log_seed_{i}.json"))

        meta = BundleMetadata(
            weights={"lgb_log": self.weights.lgb_log, "lgb_tweedie": self.weights.lgb_tweedie, "xgb_log": self.weights.xgb_log},
            num_boost_rounds=self.num_boost_rounds,
            feature_names=self.feature_names,
            categorical_features=self.categorical_features,
            seeds=self.seeds,
            trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
            forecastops_version=version,
            cv_rmsle=cv_rmsle,
        )
        (dest / "bundle.json").write_text(json.dumps(asdict(meta), indent=2))
        log.info("Saved bundle to %s", dest)

    @classmethod
    def load(cls, src: Path) -> ModelBundle:
        src = Path(src)
        meta = json.loads((src / "bundle.json").read_text())

        lgb_log_files = sorted(src.glob("lgb_log_seed_*.txt"))
        lgb_log_models = [lgb.Booster(model_file=str(p)) for p in lgb_log_files]

        lgb_tweedie = lgb.Booster(model_file=str(src / "lgb_tweedie.txt"))

        xgb_files = sorted(src.glob("xgb_log_seed_*.json"))
        xgb_models = []
        for p in xgb_files:
            m = xgb.XGBRegressor()
            m.load_model(str(p))
            xgb_models.append(m)

        weights = WeightTriple(
            lgb_log=meta["weights"]["lgb_log"],
            lgb_tweedie=meta["weights"]["lgb_tweedie"],
            xgb_log=meta["weights"]["xgb_log"],
        )
        return cls(
            lgb_log=lgb_log_models,
            lgb_tweedie=lgb_tweedie,
            xgb_log=xgb_models,
            weights=weights,
            num_boost_rounds=meta["num_boost_rounds"],
            feature_names=meta["feature_names"],
            categorical_features=meta["categorical_features"],
            seeds=meta["seeds"],
        )
