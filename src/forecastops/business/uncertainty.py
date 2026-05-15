"""Per-(store, family) demand-uncertainty estimator.

Drives:
- safety stock in :mod:`forecastops.business.replenishment`
- score_uncertainty + score_stockout_risk in :mod:`forecastops.business.exceptions`

Source of truth: forecast residuals on the last ``window_days`` of training,
grouped by ``(store_nbr, family)``. Cached to ``<bundle_dir>/demand_std.parquet``
so subsequent CLI calls don't re-backtest.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from forecastops.data.loader import RawData, load_data_cached
from forecastops.features.pipeline import preprocess
from forecastops.inference.predict import predict
from forecastops.training.bundle import ModelBundle


log = logging.getLogger(__name__)


def estimate_demand_std(
    bundle: ModelBundle,
    raw: RawData | None = None,
    *,
    data_dir: Path | str = "data/",
    window_days: int = 16,
) -> pd.DataFrame:
    """Compute per-(store, family) ``demand_std`` from forecast residuals on
    the last ``window_days`` of train.

    Returns a frame with columns:
    ``store_nbr, family, demand_std, n_obs, mean_residual``.

    Pairs with no positive sales in the window get ``demand_std = 0`` — the
    structural-zero rule will zero their forecasts anyway.
    """
    if raw is None:
        raw = load_data_cached(data_dir)

    train_max = raw.train["date"].max()
    window_start = train_max - pd.Timedelta(days=window_days - 1)
    log.info("Estimating demand_std on %s → %s", window_start.date(), train_max.date())

    # Preprocess with val_cutoff = window_start so OOF means are clean for the backtest.
    train_df, _ = preprocess(val_cutoff=window_start, raw=raw)
    backtest = train_df[train_df["date"] >= window_start].copy()

    drop = ["id", "date", "sales"]
    X = backtest.drop(columns=[c for c in drop if c in backtest.columns])
    preds = predict(bundle, X)

    backtest["pred"] = preds
    backtest["resid"] = backtest["pred"] - backtest["sales"].astype(float)

    # Convert categoricals back to plain values for clean grouping output.
    grp_keys = backtest[["store_nbr", "family"]].astype({"store_nbr": "int64", "family": "string"})
    out = (
        pd.DataFrame({
            "store_nbr": grp_keys["store_nbr"],
            "family": grp_keys["family"],
            "resid": backtest["resid"].values,
            "sales": backtest["sales"].astype(float).values,
        })
        .groupby(["store_nbr", "family"], observed=True)
        .agg(
            demand_std=("resid", "std"),
            n_obs=("resid", "size"),
            mean_residual=("resid", "mean"),
            sales_max=("sales", "max"),
        )
        .reset_index()
    )
    # NaN std happens when n_obs <= 1 (or all residuals identical). Treat as 0.
    out["demand_std"] = out["demand_std"].fillna(0.0)
    # Pairs with no positive sales in the window: demand_std forced to 0.
    out.loc[out["sales_max"] == 0, "demand_std"] = 0.0
    out = out.drop(columns=["sales_max"])
    log.info("demand_std estimated for %d pairs", len(out))
    return out


def load_or_compute(
    bundle_dir: Path | str,
    bundle: ModelBundle,
    raw: RawData | None = None,
    *,
    data_dir: Path | str = "data/",
    window_days: int = 16,
    force: bool = False,
) -> pd.DataFrame:
    """Read ``<bundle_dir>/demand_std.parquet`` if present, otherwise compute
    via :func:`estimate_demand_std` and write the cache."""
    bundle_dir = Path(bundle_dir)
    cache_path = bundle_dir / "demand_std.parquet"
    if cache_path.exists() and not force:
        log.info("Loaded cached demand_std from %s", cache_path)
        return pd.read_parquet(cache_path)
    df = estimate_demand_std(bundle, raw, data_dir=data_dir, window_days=window_days)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    log.info("Wrote cached demand_std to %s", cache_path)
    return df
