"""Scenario simulator.

Two execution paths, deliberately different:

- **Re-inference** (``promo_intensity``, ``oil_stress``): mutate the test
  feature matrix and call :func:`forecastops.inference.predict.predict`
  again. Slower (~2 s) but uses the trained model's actual response surface.
- **Post-hoc multiplier** (``demand_uplift``, ``holiday_sensitivity``):
  operate directly on the baseline forecast vector. Cheap and transparent.

The split is intentional: promo and oil are *features the model was trained
on* and behave non-linearly through the trees; uplift and holiday sensitivity
are *user-side knobs* that can stay multiplicative without lying about the
model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forecastops.data.loader import RawData, load_data_cached
from forecastops.features.pipeline import preprocess
from forecastops.inference.predict import predict
from forecastops.training.bundle import ModelBundle


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Scenario:
    """User-supplied multipliers describing a "what if" question.

    All fields default to 1.0 (no change). ``service_level`` only affects
    replenishment, never the forecast.
    """
    name: str = "scenario"
    promo_intensity: float = 1.0
    demand_uplift: float = 1.0
    holiday_sensitivity: float = 1.0
    oil_stress: float = 1.0
    service_level: float | None = None

    @classmethod
    def from_yaml(cls, path: Path | str) -> Scenario:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def is_identity(self) -> bool:
        return (
            self.promo_intensity == 1.0
            and self.demand_uplift == 1.0
            and self.holiday_sensitivity == 1.0
            and self.oil_stress == 1.0
        )


PROMO_FEATURE_COLS = (
    "onpromotion",
    "promo_lag_7", "promo_lag_14", "promo_lag_28",
    "promo_lead_1", "promo_lead_7",
    "promo_roll_7", "promo_roll_28",
    "store_day_promo_count",
)
OIL_FEATURE_COLS = ("dcoilwtico", "oil_7d", "oil_30d")


def _mutate_features(
    X_test: pd.DataFrame,
    *,
    promo_intensity: float,
    oil_stress: float,
) -> pd.DataFrame:
    """Multiplicatively scale feature columns. Returns a copy; the input
    frame is left untouched."""
    if promo_intensity == 1.0 and oil_stress == 1.0:
        return X_test
    X = X_test.copy()
    if promo_intensity != 1.0:
        for col in PROMO_FEATURE_COLS:
            if col in X.columns:
                X[col] = X[col].astype(float) * promo_intensity
    if oil_stress != 1.0:
        for col in OIL_FEATURE_COLS:
            if col in X.columns:
                X[col] = X[col].astype(float) * oil_stress
    return X


def apply_scenario(
    bundle: ModelBundle,
    raw: RawData | None = None,
    scenario: Scenario | None = None,
    *,
    data_dir: Path | str = "data/",
    baseline: np.ndarray | None = None,
) -> np.ndarray:
    """Return a scenario forecast aligned with ``raw.test["id"]``.

    Parameters
    ----------
    bundle
        A loaded :class:`ModelBundle`.
    raw
        Pre-loaded :class:`RawData`. Will be loaded from ``data_dir`` if None.
    scenario
        The ``Scenario`` to apply. None = identity.
    baseline
        Pre-computed baseline forecast (skip baseline call if supplied).
    """
    if raw is None:
        raw = load_data_cached(data_dir)
    if scenario is None:
        scenario = Scenario()

    needs_reinference = scenario.promo_intensity != 1.0 or scenario.oil_stress != 1.0

    drop = ["id", "date", "sales"]
    _, test_df = preprocess(raw=raw)
    X_test = test_df.drop(columns=[c for c in drop if c in test_df.columns])

    if needs_reinference:
        X_mut = _mutate_features(
            X_test,
            promo_intensity=scenario.promo_intensity,
            oil_stress=scenario.oil_stress,
        )
        forecast = predict(bundle, X_mut)
    elif baseline is not None:
        forecast = baseline.copy()
    else:
        forecast = predict(bundle, X_test)

    if scenario.demand_uplift != 1.0:
        forecast = forecast * scenario.demand_uplift

    if scenario.holiday_sensitivity != 1.0 and "is_holiday" in test_df.columns:
        is_holiday = test_df["is_holiday"].astype(float).values
        # Multiplier applied only on holiday rows: pred * (1 + (sens - 1) * is_holiday)
        forecast = forecast * (1.0 + (scenario.holiday_sensitivity - 1.0) * is_holiday)

    return np.clip(forecast, 0.0, None)
