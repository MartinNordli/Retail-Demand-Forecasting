"""Backwards-compat shim — real code lives in :mod:`forecastops.features.pipeline`
and :mod:`forecastops.data.loader`. New code should import directly from
``forecastops``; this module exists only so old notebooks and scripts keep
working.
"""

from forecastops.data.loader import load_data
from forecastops.features.pipeline import CATEGORICAL_COLUMNS, preprocess

__all__ = ["CATEGORICAL_COLUMNS", "load_data", "preprocess"]
