"""Config loader smoke tests."""

import pandas as pd


def test_default_config_loads(default_cfg):
    assert default_cfg.horizon_days == 16
    assert default_cfg.seeds == [11, 23, 47, 91, 137]
    assert default_cfg.cv.fold_ends == [
        pd.Timestamp("2017-08-15"),
        pd.Timestamp("2017-07-31"),
        pd.Timestamp("2017-07-15"),
    ]
    assert default_cfg.cv.best_iter_inflate == 1.1
    assert default_cfg.models.lgb_log.num_boost_round == 16000
    assert default_cfg.models.xgb_log.num_boost_round == 12000
    assert default_cfg.postprocess.structural_zero_window_days == 60


def test_test_small_config_loads(test_cfg):
    # The fast smoke config has been tuned for tests, check the relevant overrides.
    assert test_cfg.seeds == [11]
    assert len(test_cfg.cv.fold_ends) == 1
    assert test_cfg.models.lgb_log.num_boost_round == 30
    assert test_cfg.models.lgb_log.early_stopping_rounds == 10
