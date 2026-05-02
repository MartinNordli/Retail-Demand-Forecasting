"""Generate the visualizations referenced from README.md.

Runs a single 16-day backtest (val window = last 16 days of train) so we have a
true predicted-vs-actual comparison on a held-out window, then saves four
figures into ``outputs/``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb

import data_processing
import feature_engineering
import evaluate

importlib.reload(feature_engineering)
importlib.reload(data_processing)
importlib.reload(evaluate)

from data_processing import preprocess, CATEGORICAL_COLUMNS  # noqa: E402
from evaluate import rmsle  # noqa: E402


OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    train_max = raw_train["date"].max()
    val_start = train_max - pd.Timedelta(days=15)

    print(f"Backtest window: {val_start.date()} -> {train_max.date()}")
    train_df, _ = preprocess(val_cutoff=val_start)
    tr = train_df[train_df["date"] < val_start]
    va = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= train_max)]

    drop = ["id", "date", "sales"]
    X_tr = tr.drop(columns=drop)
    y_tr = np.log1p(tr["sales"].astype(float))
    X_va = va.drop(columns=drop)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in X_tr.columns]

    params = dict(
        objective="regression", metric="rmse", learning_rate=0.03, num_leaves=127,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, verbose=-1, seed=11,
    )
    ds_tr = lgb.Dataset(X_tr, y_tr, categorical_feature=cat_cols)
    model = lgb.train(params, ds_tr, num_boost_round=2500,
                      callbacks=[lgb.log_evaluation(0)])
    preds = np.clip(np.expm1(model.predict(X_va)), 0, None)
    truth = va["sales"].astype(float).values
    score = rmsle(truth, preds)
    print(f"backtest RMSLE: {score:.4f}")

    plot_df = va[["date", "store_nbr", "family", "sales"]].copy()
    plot_df["pred"] = preds

    _plot_daily_total(plot_df, score)
    _plot_per_family(plot_df)
    _plot_scatter(plot_df)
    _plot_per_store_residual(plot_df)
    _plot_history(raw_train, plot_df)
    print("\nWrote:")
    for f in sorted(OUT.glob("*.png")):
        print(f"  {f.relative_to(OUT.parent)}")


def _plot_daily_total(plot_df: pd.DataFrame, score: float) -> None:
    daily = plot_df.groupby("date")[["sales", "pred"]].sum()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(daily.index, daily["sales"], marker="o", linewidth=2, label="Actual", color="#1f77b4")
    ax.plot(daily.index, daily["pred"], marker="s", linewidth=2, linestyle="--",
            label="Predicted", color="#ff7f0e")
    ax.set_title(f"Held-out backtest — daily total sales (RMSLE {score:.4f})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total sales")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "01_daily_predicted_vs_actual.png", dpi=140)
    plt.close(fig)


def _plot_per_family(plot_df: pd.DataFrame) -> None:
    by_fam = (
        plot_df.groupby("family")
        .apply(lambda d: rmsle(d["sales"].values, d["pred"].values), include_groups=False)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#2ca02c" if v < 0.30 else "#1f77b4" if v < 0.40 else "#d62728" for v in by_fam.values]
    ax.barh(by_fam.index, by_fam.values, color=colors)
    overall = rmsle(plot_df["sales"].values, plot_df["pred"].values)
    ax.axvline(overall, color="black", linestyle="--", linewidth=1, label=f"overall {overall:.3f}")
    ax.set_xlabel("RMSLE")
    ax.set_title("Backtest RMSLE per product family (lower is better)")
    ax.legend()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "02_per_family_rmsle.png", dpi=140)
    plt.close(fig)


def _plot_scatter(plot_df: pd.DataFrame) -> None:
    nz = plot_df[plot_df["sales"] > 0]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(np.log1p(nz["sales"]), np.log1p(nz["pred"]), s=4, alpha=0.15, color="#1f77b4")
    lims = [0, max(np.log1p(nz["sales"]).max(), np.log1p(nz["pred"]).max()) * 1.02]
    ax.plot(lims, lims, color="red", linewidth=1, linestyle="--", label="perfect")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("log1p(actual sales)")
    ax.set_ylabel("log1p(predicted sales)")
    ax.set_title("Predicted vs actual (log1p, non-zero rows)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "03_scatter_log1p.png", dpi=140)
    plt.close(fig)


def _plot_per_store_residual(plot_df: pd.DataFrame) -> None:
    plot_df = plot_df.copy()
    plot_df["resid"] = np.log1p(plot_df["pred"]) - np.log1p(plot_df["sales"])
    by_store = plot_df.groupby("store_nbr")["resid"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#1f77b4" if v >= 0 else "#ff7f0e" for v in by_store.values]
    ax.bar(by_store.index.astype(str), by_store.values, color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("store_nbr")
    ax.set_ylabel("mean(log1p(pred) − log1p(actual))")
    ax.set_title("Per-store mean log-residual (positive = over-prediction)")
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=90, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_per_store_residual.png", dpi=140)
    plt.close(fig)


def _plot_history(raw_train: pd.DataFrame, plot_df: pd.DataFrame) -> None:
    monthly = raw_train.set_index("date")["sales"].resample("MS").sum() / 1e6
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(monthly.index, monthly.values, color="#1f77b4", linewidth=1.5)
    ax.fill_between(monthly.index, 0, monthly.values, alpha=0.15, color="#1f77b4")
    earthquake = pd.Timestamp("2016-04-16")
    ax.axvline(earthquake, color="#d62728", linestyle="--", linewidth=1)
    ax.text(earthquake, monthly.max() * 0.92, "  2016 earthquake", color="#d62728", fontsize=9)
    bt_start = plot_df["date"].min()
    bt_end = plot_df["date"].max()
    ax.axvspan(bt_start, bt_end, color="#ff7f0e", alpha=0.25, label="backtest window")
    ax.set_title("Total monthly sales across all stores & families (millions)")
    ax.set_ylabel("sales (M)")
    ax.set_xlabel("month")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "00_history.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
