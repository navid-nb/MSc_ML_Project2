"""
Feature engineering module.

Contains:
- RealizedVolCalculator: Computes daily RVol from TAQ data
- UniverseSelector: Filters options universe
"""

from src.features.realized import RealizedVolCalculator, compute_realized_volatility_from_daily
from src.features.universe import UniverseSelector

__all__ = [
    "RealizedVolCalculator",
    "compute_realized_volatility_from_daily",
    "UniverseSelector",
]

