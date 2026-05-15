"""Single-fold smoke test using the test_small config (LR=0.05, 30 rounds).

Asserts the CV pipeline runs end-to-end and produces sane numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from forecastops.evaluate.folds import make_rolling_folds
from forecastops.training.cv import run_fold


REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_DATA = (REPO_ROOT / "data" / "train.csv").exists()


@pytest.mark.skipif(not HAS_DATA, reason="Kaggle CSVs not present")
def test_run_fold_smoke(test_cfg):
    folds = make_rolling_folds(
        train_max_date=__import__("pandas").Timestamp("2017-08-15"),
        fold_ends=test_cfg.cv.fold_ends,
        horizon_days=test_cfg.horizon_days,
    )
    res = run_fold(test_cfg, folds[0])

    # All three model heads should produce some predictions and a non-trivial best_iter.
    assert set(res.preds.keys()) == {"lgb_log", "lgb_tweedie", "xgb_log"}
    for k in ("lgb_log", "lgb_tweedie", "xgb_log"):
        assert res.best_iters[k] > 0, f"{k} best_iter not > 0"
        assert res.preds[k].shape == res.truth.shape
        # Model is intentionally undertrained (30 rounds), so RMSLE will be loose,
        # but it should still be a finite, positive number.
        assert 0 < res.rmsle[k] < 10, f"{k} RMSLE out of plausible range: {res.rmsle[k]}"
