"""FastAPI app factory.

Loads a :class:`ModelBundle` once at startup, keeps it (plus the cached raw
data, baseline forecast, and demand_std table) in app state so every request
is a thin transformation on top.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI

from forecastops.business.replenishment import predictions_to_long_frame
from forecastops.business.uncertainty import load_or_compute
from forecastops.data.loader import RawData, load_data_cached
from forecastops.features.pipeline import preprocess
from forecastops.inference.predict import predict
from forecastops.inference.postprocess import apply_structural_zeros
from forecastops.training.bundle import ModelBundle


log = logging.getLogger(__name__)


@dataclass
class AppState:
    bundle: ModelBundle
    bundle_dir: Path
    raw: RawData
    test_keys: pd.DataFrame
    baseline_forecast: np.ndarray
    forecast_long: pd.DataFrame
    demand_std: pd.DataFrame
    structural_zero_pairs: set[tuple[int, str]]
    data_dir: Path
    bundle_meta: dict


def _load_state(bundle_dir: Path, data_dir: Path) -> AppState:
    bundle_dir = Path(bundle_dir)
    data_dir = Path(data_dir)

    bundle = ModelBundle.load(bundle_dir)
    bundle_meta = json.loads((bundle_dir / "bundle.json").read_text())
    raw = load_data_cached(data_dir)

    _, test_df = preprocess(raw=raw)
    drop = ["id", "date", "sales"]
    X_test = test_df.drop(columns=[c for c in drop if c in test_df.columns])
    raw_baseline = predict(bundle, X_test)

    test_ids = test_df["id"].values
    baseline_postprocessed = apply_structural_zeros(
        raw_baseline, raw.train, raw.test, test_ids=test_ids,
    )
    test_keys = test_df[["id", "store_nbr", "family", "date"]].copy()
    test_keys["store_nbr"] = test_keys["store_nbr"].astype(int)
    test_keys["family"] = test_keys["family"].astype(str)
    forecast_long = predictions_to_long_frame(baseline_postprocessed, test_keys)

    demand_std = load_or_compute(bundle_dir, bundle, raw=raw, data_dir=data_dir)

    # Identify structural-zero pairs from the bundle's view of train history.
    test_start = raw.test["date"].min()
    window_start = test_start - pd.Timedelta(days=60)
    recent = raw.train[(raw.train["date"] >= window_start) & (raw.train["date"] < test_start)]
    max_recent = recent.groupby(["store_nbr", "family"], observed=True)["sales"].max().reset_index()
    zero_pairs = max_recent.loc[max_recent["sales"] == 0, ["store_nbr", "family"]]
    structural_zero_pairs = set(map(tuple, zero_pairs.astype({"store_nbr": int, "family": str}).to_numpy()))

    log.info(
        "Loaded bundle from %s (%d structural-zero pairs, %d demand_std rows)",
        bundle_dir, len(structural_zero_pairs), len(demand_std),
    )
    return AppState(
        bundle=bundle,
        bundle_dir=bundle_dir,
        raw=raw,
        test_keys=test_keys,
        baseline_forecast=baseline_postprocessed,
        forecast_long=forecast_long,
        demand_std=demand_std,
        structural_zero_pairs=structural_zero_pairs,
        data_dir=data_dir,
        bundle_meta=bundle_meta,
    )


def create_app(bundle_dir: str | Path | None = None, data_dir: str | Path | None = None) -> FastAPI:
    """Build a configured FastAPI app. ``bundle_dir`` may also come from the
    ``FORECASTOPS_MODEL_DIR`` env var; ``data_dir`` from ``FORECASTOPS_DATA_DIR``.
    """
    bundle_dir = Path(bundle_dir or os.environ.get("FORECASTOPS_MODEL_DIR", "models/v2"))
    data_dir = Path(data_dir or os.environ.get("FORECASTOPS_DATA_DIR", "data/"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.fo = _load_state(bundle_dir, data_dir)
        yield

    app = FastAPI(title="ForecastOps for Retail", version="0.3.0", lifespan=lifespan)

    from forecastops.api.routes import register_routes
    register_routes(app)
    return app


# Convenience: a module-level "default" app for `uvicorn forecastops.api.app:app`.
# Lazily configured from env vars at import time.
app = create_app()
