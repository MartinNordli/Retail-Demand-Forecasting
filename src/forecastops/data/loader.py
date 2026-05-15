"""Raw-data loading with mtime-based memoization.

Reading the 6 input CSVs takes ~3 seconds; doing it three times during CV is
wasted I/O. ``load_data_cached`` keeps the parsed frames in a module-level
cache keyed on ``(directory, mtime)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RawData:
    train: pd.DataFrame
    test: pd.DataFrame
    stores: pd.DataFrame
    oil: pd.DataFrame
    holidays: pd.DataFrame
    transactions: pd.DataFrame


_FILES = ["train.csv", "test.csv", "stores.csv", "oil.csv", "holidays_events.csv", "transactions.csv"]
_CACHE: dict[tuple, RawData] = {}


def _cache_key(data_dir: Path) -> tuple:
    return (str(data_dir.resolve()), tuple(int((data_dir / f).stat().st_mtime_ns) for f in _FILES))


def load_data(dataset_path: str | Path = "data/") -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Load the six raw CSVs. Backwards-compatible signature with the legacy
    ``data_processing.load_data``."""
    p = Path(dataset_path)
    train = pd.read_csv(p / "train.csv", parse_dates=["date"])
    test = pd.read_csv(p / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(p / "stores.csv")
    oil = pd.read_csv(p / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(p / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(p / "transactions.csv", parse_dates=["date"])
    return train, test, stores, oil, holidays, transactions


def load_data_cached(dataset_path: str | Path = "data/") -> RawData:
    """Cached variant that returns a ``RawData`` dataclass and reuses parsed
    frames if the file mtimes haven't changed."""
    p = Path(dataset_path)
    key = _cache_key(p)
    if key not in _CACHE:
        train, test, stores, oil, holidays, transactions = load_data(p)
        _CACHE[key] = RawData(train, test, stores, oil, holidays, transactions)
    return _CACHE[key]


def clear_cache() -> None:
    _CACHE.clear()
