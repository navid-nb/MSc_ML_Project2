"""
Feature Engineering module for XGBoost hedging strategy (Phase 3).

This module contains components for:
- Task 3.1: Beta feature computation and alignment
- Task 3.2: VIX features
- Task 3.3: Realized volatility features
- Task 3.4: Contract characteristics
- Task 3.5: Full feature matrix assembly
"""

from src.feature_engineer.beta_features import (
    ParametricGoncalvesFactors,
    BetaCalibrator,
    BetaFeatureExtractor,
    plot_betas,
)

from src.feature_engineer.vix_features import (
    VIXFeatureExtractor,
    plot_vix_features,
)

from src.feature_engineer.rvol_features import (
    RVolFeatureExtractor,
    plot_rvol_features,
)

from src.feature_engineer.contract_features import (
    ContractFeatureExtractor,
    plot_contract_features,
)

from src.feature_engineer.feature_matrix import (
    FeatureMatrixAssembler,
    plot_feature_distributions,
    plot_feature_correlations,
)

__all__ = [
    # Beta features (Task 3.1)
    "ParametricGoncalvesFactors",
    "BetaCalibrator",
    "BetaFeatureExtractor",
    "plot_betas",
    # VIX features (Task 3.2)
    "VIXFeatureExtractor",
    "plot_vix_features",
    # RVol features (Task 3.3)
    "RVolFeatureExtractor",
    "plot_rvol_features",
    # Contract features (Task 3.4)
    "ContractFeatureExtractor",
    "plot_contract_features",
    # Feature matrix (Task 3.5)
    "FeatureMatrixAssembler",
    "plot_feature_distributions",
    "plot_feature_correlations",
]

