"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from forecastops.config import Config, load_config


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def default_cfg() -> Config:
    return load_config(REPO_ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def test_cfg() -> Config:
    return load_config(REPO_ROOT / "configs" / "test_small.yaml")
