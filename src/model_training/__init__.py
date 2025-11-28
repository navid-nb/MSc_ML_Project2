"""
Model Training module for XGBoost hedging strategy (Phase 4).

This module contains components for:
- Task 4.1: Walk-forward validation splits
- Task 4.2: XGBoost model training
- Task 4.3: Model evaluation
"""

from src.model_training.walk_forward import WalkForwardValidator
from src.model_training.xgboost_trainer import XGBoostHedgeTrainer

__all__ = [
    "WalkForwardValidator",
    "XGBoostHedgeTrainer",
]

