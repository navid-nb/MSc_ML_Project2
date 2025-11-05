"""
Functions package for MATH60610A Option Strategy Project.

This package contains all data loading, feature engineering, models,
optimization, backtesting, and utility functions for the project.

Modules:
--------
- data: Data loading from OptionMetrics and external sources
- features: Feature engineering pipeline
- models: ML models (volatility forecast, tail risk, etc.)
- optimization: Portfolio optimization and hedge decision engine
- backtesting: Backtesting framework
- evaluation: Performance metrics and visualization
- utils: Utility functions (date handling, validation, logging)
"""

# Import key data loading functions for easy access
from .data import (
    load_volsurf,
    load_opprcd,
    load_secprd,
    load_opvold,
    load_zerocd,
    load_vix,
    load_all_essential_data,
)

__version__ = '0.1.0'

__all__ = [
    'load_volsurf',
    'load_opprcd',
    'load_secprd',
    'load_opvold',
    'load_zerocd',
    'load_vix',
    'load_all_essential_data',
]

