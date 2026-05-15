"""Command-line interface — single ``forecastops`` script with subcommands.

Subcommands:
  train     CV → tune ensemble weights → full retrain (5-seed bag) → save bundle
  predict   load bundle → score test.csv → apply structural-zero rule → write submission
  evaluate  run a single fold against a custom config and print RMSLE breakdown
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from forecastops.config import Config, load_config


log = logging.getLogger("forecastops")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# --- subcommand: train -------------------------------------------------------

def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)

    from forecastops.training.cv import run_cv
    from forecastops.training.weights import tune_ensemble_weights
    from forecastops.training.retrain import train_full

    log.info("Running CV across %d folds", len(cfg.cv.fold_ends))
    cv = run_cv(cfg)

    weights, cv_score = tune_ensemble_weights(cv, step=cfg.ensemble.weight_grid_step)
    log.info("Pooled CV RMSLE = %.4f at weights %s", cv_score, weights)

    bundle = train_full(cfg, cv, weights)
    output_dir = Path(args.output_dir) if args.output_dir else cfg.paths.models_dir / "default"
    bundle.save(output_dir, cv_rmsle=float(cv_score))
    log.info("Wrote bundle to %s (CV RMSLE %.4f)", output_dir, cv_score)
    print(f"CV RMSLE: {cv_score:.4f}")
    print(f"Weights: lgb_log={weights.lgb_log:.2f}  lgb_tw={weights.lgb_tweedie:.2f}  xgb_log={weights.xgb_log:.2f}")
    print(f"Bundle:  {output_dir}")
    return 0


# --- subcommand: predict -----------------------------------------------------

def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else None
    _setup_logging(cfg.log_level if cfg else "INFO")

    from forecastops.training.bundle import ModelBundle
    from forecastops.inference.predict import predict
    from forecastops.inference.postprocess import apply_structural_zeros
    from forecastops.data.loader import load_data_cached
    from forecastops.features.pipeline import preprocess

    bundle = ModelBundle.load(Path(args.model_dir))
    log.info("Loaded bundle (%d LGBM-log seeds, %d XGB seeds)", len(bundle.lgb_log), len(bundle.xgb_log))

    data_dir = Path(args.data_dir) if args.data_dir else (cfg.paths.data_dir if cfg else Path("data/"))
    raw = load_data_cached(data_dir)
    kwargs: dict = {}
    if cfg is not None:
        kwargs = {
            "payday_days": cfg.features.payday_days_of_month,
            "earthquake_window": cfg.features.earthquake_window,
        }
    _, test_df = preprocess(raw=raw, **kwargs)

    X_test = test_df.drop(columns=[c for c in ["id", "date", "sales"] if c in test_df.columns])
    preds = predict(bundle, X_test)

    window_days = cfg.postprocess.structural_zero_window_days if cfg else 60
    preds = apply_structural_zeros(
        preds, raw.train, raw.test, test_ids=test_df["id"].values, window_days=window_days
    )

    submission = pd.DataFrame({"id": test_df["id"].values, "sales": preds}).sort_values("id").reset_index(drop=True)
    out = Path(args.output)
    submission.to_csv(out, index=False)
    log.info("Wrote %d rows to %s (zeros: %d)", len(submission), out, int((submission["sales"] == 0).sum()))
    print(f"Wrote {out}")
    return 0


# --- subcommand: evaluate ----------------------------------------------------

def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)

    from forecastops.training.cv import run_fold
    from forecastops.evaluate.folds import make_rolling_folds
    from forecastops.evaluate.metrics import rmsle

    folds = make_rolling_folds(
        train_max_date=pd.Timestamp("2017-08-15"),
        fold_ends=cfg.cv.fold_ends[:1],
        horizon_days=cfg.horizon_days,
    )
    fold = folds[0]
    res = run_fold(cfg, fold)

    print(f"\nFold val window: {fold.val_start.date()} → {fold.val_end.date()}")
    print(f"  lgb_log     RMSLE = {res.rmsle['lgb_log']:.4f}   best_iter = {res.best_iters['lgb_log']}")
    print(f"  lgb_tweedie RMSLE = {res.rmsle['lgb_tweedie']:.4f}   best_iter = {res.best_iters['lgb_tweedie']}")
    print(f"  xgb_log     RMSLE = {res.rmsle['xgb_log']:.4f}   best_iter = {res.best_iters['xgb_log']}")

    # Combined ensemble score with default 0.6/0/0.4 (last known good weights from prior runs)
    blend = 0.6 * res.preds["lgb_log"] + 0.0 * res.preds["lgb_tweedie"] + 0.4 * res.preds["xgb_log"]
    print(f"  ensemble    RMSLE = {rmsle(res.truth, blend):.4f}   (default 0.6/0/0.4 weights)")
    return 0


# --- helpers shared by business subcommands ---------------------------------

def _build_baseline_state(cfg, model_dir: Path):
    """Mirror the FastAPI startup hook so batch CLIs and the API see the same state."""
    from forecastops.business.uncertainty import load_or_compute
    from forecastops.business.replenishment import predictions_to_long_frame
    from forecastops.data.loader import load_data_cached
    from forecastops.features.pipeline import preprocess
    from forecastops.inference.predict import predict
    from forecastops.inference.postprocess import apply_structural_zeros
    from forecastops.training.bundle import ModelBundle

    bundle = ModelBundle.load(model_dir)
    raw = load_data_cached(cfg.paths.data_dir)
    _, test_df = preprocess(raw=raw)
    drop = ["id", "date", "sales"]
    X_test = test_df.drop(columns=[c for c in drop if c in test_df.columns])
    raw_baseline = predict(bundle, X_test)
    test_ids = test_df["id"].values
    baseline = apply_structural_zeros(raw_baseline, raw.train, raw.test, test_ids=test_ids,
                                      window_days=cfg.business.structural_zero_window_days)

    test_keys = test_df[["id", "store_nbr", "family", "date"]].copy()
    test_keys["store_nbr"] = test_keys["store_nbr"].astype(int)
    test_keys["family"] = test_keys["family"].astype(str)
    forecast_long = predictions_to_long_frame(baseline, test_keys)

    demand_std = load_or_compute(model_dir, bundle, raw=raw, data_dir=cfg.paths.data_dir)

    test_start = raw.test["date"].min()
    window_start = test_start - pd.Timedelta(days=cfg.business.structural_zero_window_days)
    recent = raw.train[(raw.train["date"] >= window_start) & (raw.train["date"] < test_start)]
    max_recent = recent.groupby(["store_nbr", "family"], observed=True)["sales"].max().reset_index()
    zero_pairs = max_recent.loc[max_recent["sales"] == 0, ["store_nbr", "family"]]
    structural_zero_pairs = set(map(tuple, zero_pairs.astype({"store_nbr": int, "family": str}).to_numpy()))

    return bundle, raw, test_keys, baseline, forecast_long, demand_std, structural_zero_pairs


def _resolve_inventory_arg(cfg, raw, inventory_path: Path | None):
    from forecastops.business.inventory import InventorySnapshot
    if inventory_path is None:
        log.info("No --inventory supplied; using synthetic snapshot")
        return InventorySnapshot.synthetic(
            raw,
            days_of_cover=cfg.business.days_of_cover_default,
            lead_time_days=cfg.business.lead_time_days_default,
            service_level=cfg.business.service_level,
        ).df
    return InventorySnapshot.from_csv(
        inventory_path,
        default_lead_time_days=cfg.business.lead_time_days_default,
        default_service_level=cfg.business.service_level,
    ).df


# --- subcommand: replenish ---------------------------------------------------

def _cmd_replenish(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    from forecastops.business.replenishment import recommend_orders

    bundle, raw, _, _, forecast_long, demand_std, sz_pairs = _build_baseline_state(cfg, args.model_dir)
    inv = _resolve_inventory_arg(cfg, raw, args.inventory)
    plan = recommend_orders(
        forecast_long=forecast_long, inventory=inv, demand_std=demand_std,
        structural_zero_pairs=sz_pairs,
    )
    plan.to_csv(args.output)
    print(f"Wrote {args.output}  ({len(plan)} rows)")
    return 0


# --- subcommand: scenario ----------------------------------------------------

def _cmd_scenario(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    from forecastops.business.scenarios import Scenario, apply_scenario

    bundle, raw, test_keys, baseline, _, _, _ = _build_baseline_state(cfg, args.model_dir)
    sc = Scenario.from_yaml(args.params)
    scen = apply_scenario(bundle, raw=raw, scenario=sc, baseline=baseline)

    out = test_keys[["id", "store_nbr", "family", "date"]].copy()
    out["baseline"] = baseline
    out["scenario"] = scen
    out["delta"] = scen - baseline
    out.sort_values("id").to_csv(args.output, index=False)
    print(f"Wrote {args.output}  ({len(out)} rows; "
          f"total baseline={baseline.sum():.0f}  scenario={scen.sum():.0f}  "
          f"delta={(scen.sum()-baseline.sum())/baseline.sum()*100:+.1f}%)")
    return 0


# --- subcommand: exceptions --------------------------------------------------

def _cmd_exceptions(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    from forecastops.business.exceptions import PriorityWeights, prioritize

    bundle, raw, _, _, forecast_long, demand_std, _ = _build_baseline_state(cfg, args.model_dir)
    inv = _resolve_inventory_arg(cfg, raw, args.inventory)
    weights = PriorityWeights(
        volume=cfg.business.priority_weights.volume,
        uncertainty=cfg.business.priority_weights.uncertainty,
        wow_change=cfg.business.priority_weights.wow_change,
        stockout_risk=cfg.business.priority_weights.stockout_risk,
    )
    table = prioritize(forecast_long=forecast_long, inventory=inv,
                       demand_std=demand_std, weights=weights, top=args.top)
    table.to_csv(args.output)
    print(f"Wrote {args.output}  ({len(table)} rows)")
    return 0


# --- subcommand: serve -------------------------------------------------------

def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    import os
    os.environ["FORECASTOPS_MODEL_DIR"] = str(args.model_dir)
    if args.data_dir:
        os.environ["FORECASTOPS_DATA_DIR"] = str(args.data_dir)
    log.info("Starting forecastops API on %s:%d (model_dir=%s)", args.host, args.port, args.model_dir)
    uvicorn.run("forecastops.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


# --- subcommand: dashboard ---------------------------------------------------

def _cmd_dashboard(args: argparse.Namespace) -> int:
    import os
    import subprocess
    repo_root = Path(__file__).resolve().parents[2]
    home_py = repo_root / "streamlit_app" / "Home.py"
    if not home_py.exists():
        log.error("streamlit_app/Home.py not found at %s", home_py)
        return 1
    env = os.environ.copy()
    env["FORECASTOPS_API_URL"] = args.api_url
    log.info("Starting Streamlit on port %d (API at %s)", args.port, args.api_url)
    cmd = [sys.executable, "-m", "streamlit", "run", str(home_py),
           "--server.port", str(args.port)]
    return subprocess.call(cmd, env=env)


# --- argument parser ---------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forecastops", description="ForecastOps for Retail")
    sub = p.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="run CV + retrain + save bundle")
    train.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    train.add_argument("--output-dir", type=Path, default=None, help="where to save the bundle (default: paths.models_dir/default)")
    train.set_defaults(func=_cmd_train)

    pred = sub.add_parser("predict", help="load a bundle and write submission.csv")
    pred.add_argument("--model-dir", type=Path, required=True)
    pred.add_argument("--output", type=Path, default=Path("submission.csv"))
    pred.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    pred.add_argument("--data-dir", type=Path, default=None)
    pred.set_defaults(func=_cmd_predict)

    ev = sub.add_parser("evaluate", help="run one fold and print RMSLE breakdown")
    ev.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ev.set_defaults(func=_cmd_evaluate)

    repl = sub.add_parser("replenish", help="recommend per-pair order quantities")
    repl.add_argument("--model-dir", type=Path, required=True)
    repl.add_argument("--inventory", type=Path, default=None,
                      help="CSV; if omitted, a synthetic snapshot is generated")
    repl.add_argument("--output", type=Path, default=Path("orders.csv"))
    repl.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    repl.set_defaults(func=_cmd_replenish)

    scen = sub.add_parser("scenario", help="run a what-if scenario forecast")
    scen.add_argument("--model-dir", type=Path, required=True)
    scen.add_argument("--params", type=Path, required=True, help="YAML scenario file")
    scen.add_argument("--output", type=Path, default=Path("scenario.csv"))
    scen.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    scen.set_defaults(func=_cmd_scenario)

    exc = sub.add_parser("exceptions", help="rank store-family pairs by priority")
    exc.add_argument("--model-dir", type=Path, required=True)
    exc.add_argument("--inventory", type=Path, default=None)
    exc.add_argument("--top", type=int, default=50)
    exc.add_argument("--output", type=Path, default=Path("exceptions.csv"))
    exc.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    exc.set_defaults(func=_cmd_exceptions)

    srv = sub.add_parser("serve", help="run the FastAPI surface (uvicorn)")
    srv.add_argument("--model-dir", type=Path, required=True)
    srv.add_argument("--host", type=str, default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--data-dir", type=Path, default=None)
    srv.set_defaults(func=_cmd_serve)

    dash = sub.add_parser("dashboard", help="run the Streamlit demand-planner")
    dash.add_argument("--api-url", type=str, default="http://127.0.0.1:8000",
                      help="URL of a running `forecastops serve` instance")
    dash.add_argument("--port", type=int, default=8501)
    dash.set_defaults(func=_cmd_dashboard)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
