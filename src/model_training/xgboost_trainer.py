"""
XGBoost model training for hedge weight prediction.

This module trains an XGBoost regressor to predict optimal hedge weights
using walk-forward validation.

Key considerations:
- Small dataset (~180 samples) → conservative hyperparameters
- Regression task (predict continuous w_opt in [0, 0.10])
- Walk-forward validation to prevent look-ahead bias
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from dataclasses import dataclass

from src.model_training.walk_forward import WalkForwardValidator, SplitInfo


@dataclass
class PredictionResult:
    """Results from a single split prediction."""
    split_id: int
    dates: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    rmse: float
    mae: float
    r2: float


class XGBoostHedgeTrainer:
    """
    Trains XGBoost model for hedge weight prediction.
    
    Uses conservative hyperparameters suitable for small datasets:
    - Shallow trees (max_depth=3)
    - Strong regularization (reg_alpha, reg_lambda)
    - High min_child_weight
    """
    
    # Default hyperparameters (conservative for ~180 samples)
    DEFAULT_PARAMS = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "reg_alpha": 1.0,      # L1 regularization
        "reg_lambda": 1.0,     # L2 regularization
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
    }
    
    def __init__(self, params: Dict = None):
        """
        Initialize the trainer.
        
        Args:
            params: XGBoost hyperparameters. Uses defaults if not provided.
        """
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model: Optional[XGBRegressor] = None
        self.results: List[PredictionResult] = []
        self.feature_cols: List[str] = []
        self.feature_importance: Optional[pd.DataFrame] = None
    
    def train_walk_forward(
        self,
        training_df: pd.DataFrame,
        feature_cols: List[str],
        validator: WalkForwardValidator,
        target_col: str = "w_opt",
        clip_predictions: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Train model using walk-forward validation.
        
        Args:
            training_df: Complete training DataFrame
            feature_cols: List of feature column names
            validator: WalkForwardValidator with splits already created
            target_col: Name of target column
            clip_predictions: Whether to clip predictions to [0, 0.10]
            verbose: Whether to print progress
            
        Returns:
            DataFrame with all predictions
        """
        self.feature_cols = feature_cols
        self.results = []
        
        if verbose:
            print(f"\n{'=' * 60}")
            print("TRAINING XGBOOST WITH WALK-FORWARD VALIDATION")
            print("=" * 60)
            print(f"Features: {len(feature_cols)}")
            print(f"Splits: {len(validator.splits)}")
            print(f"Hyperparameters: {self.params}")
        
        # Store feature importances from each split
        all_importances = []
        
        for split in validator.splits:
            if verbose:
                print(f"\n--- Split {split.split_id}: Test {split.test_start.year} ---")
            
            # Get data for this split
            data = validator.get_split_data(
                training_df, split, feature_cols, target_col
            )
            
            # Train model
            model = XGBRegressor(**self.params)
            model.fit(data["X_train"], data["y_train"])
            
            # Predict
            y_pred = model.predict(data["X_test"])
            
            # Clip predictions if requested
            if clip_predictions:
                y_pred = np.clip(y_pred, 0, 0.10)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(data["y_test"], y_pred))
            mae = mean_absolute_error(data["y_test"], y_pred)
            r2 = r2_score(data["y_test"], y_pred)
            
            if verbose:
                print(f"  Train samples: {len(data['y_train'])}, Test samples: {len(data['y_test'])}")
                print(f"  RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.3f}")
            
            # Store results
            result = PredictionResult(
                split_id=split.split_id,
                dates=data["dates_test"],
                y_true=data["y_test"],
                y_pred=y_pred,
                rmse=rmse,
                mae=mae,
                r2=r2,
            )
            self.results.append(result)
            
            # Store feature importance
            importance_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": model.feature_importances_,
                "split_id": split.split_id,
            })
            all_importances.append(importance_df)
            
            # Keep last model
            self.model = model
        
        # Aggregate feature importance
        if all_importances:
            self.feature_importance = pd.concat(all_importances)
            self.feature_importance = self.feature_importance.groupby("feature")["importance"].mean()
            self.feature_importance = self.feature_importance.sort_values(ascending=False)
        
        # Create predictions DataFrame
        predictions_df = self._create_predictions_df()
        
        if verbose:
            self._print_summary(predictions_df)
        
        return predictions_df
    
    def _create_predictions_df(self) -> pd.DataFrame:
        """Create DataFrame with all predictions."""
        all_rows = []
        
        for result in self.results:
            for i in range(len(result.dates)):
                all_rows.append({
                    "date": result.dates[i],
                    "y_true": result.y_true[i],
                    "y_pred": result.y_pred[i],
                    "split_id": result.split_id,
                })
        
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        
        return df
    
    def _print_summary(self, predictions_df: pd.DataFrame) -> None:
        """Print summary of training results."""
        print(f"\n{'=' * 60}")
        print("WALK-FORWARD TRAINING SUMMARY")
        print("=" * 60)
        
        # Overall metrics
        y_true = predictions_df["y_true"].values
        y_pred = predictions_df["y_pred"].values
        
        overall_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        overall_mae = mean_absolute_error(y_true, y_pred)
        overall_r2 = r2_score(y_true, y_pred)
        
        print(f"\nOverall Metrics (all test periods):")
        print(f"  RMSE: {overall_rmse:.4f}")
        print(f"  MAE:  {overall_mae:.4f}")
        print(f"  R²:   {overall_r2:.3f}")
        
        # Directional accuracy
        avg_w = y_true.mean()
        direction_correct = ((y_pred > avg_w) == (y_true > avg_w)).mean()
        print(f"  Directional Accuracy: {direction_correct*100:.1f}%")
        
        # Feature importance
        if self.feature_importance is not None:
            print(f"\nTop 5 Most Important Features:")
            for feature, importance in self.feature_importance.head(5).items():
                print(f"  {feature}: {importance:.3f}")
    
    def evaluate(self, predictions_df: pd.DataFrame = None) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            predictions_df: Optional predictions DataFrame (uses internal if not provided)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if predictions_df is None:
            predictions_df = self._create_predictions_df()
        
        y_true = predictions_df["y_true"].values
        y_pred = predictions_df["y_pred"].values
        
        # Basic metrics
        metrics = {
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }
        
        # Directional accuracy
        avg_w = y_true.mean()
        metrics["directional_accuracy"] = ((y_pred > avg_w) == (y_true > avg_w)).mean()
        
        # Per-split metrics
        metrics["per_split"] = []
        for result in self.results:
            metrics["per_split"].append({
                "split_id": result.split_id,
                "rmse": result.rmse,
                "mae": result.mae,
                "r2": result.r2,
            })

        print("=" * 60)
        print("MODEL EVALUATION SUMMARY")
        print("=" * 60)
        print(f"\nOverall Metrics:")
        print(f"  RMSE: {metrics['rmse']:.4f} ({metrics['rmse'] * 100:.2f}%)")
        print(f"  MAE:  {metrics['mae']:.4f} ({metrics['mae'] * 100:.2f}%)")
        print(f"  R²:   {metrics['r2']:.3f}")
        print(f"  Directional Accuracy: {metrics['directional_accuracy'] * 100:.1f}%")

        print(f"\nPer-Split Performance:")
        for split in metrics['per_split']:
            print(f"  Split {split['split_id']}: RMSE={split['rmse']:.4f}, R²={split['r2']:.3f}")

        return metrics
    
    def get_feature_importance(self) -> pd.Series:
        """Return feature importance (averaged across splits)."""
        return self.feature_importance


def plot_predictions(predictions_df: pd.DataFrame, title: str = None) -> None:
    """
    Plot predicted vs actual hedge weights over time.
    
    Args:
        predictions_df: DataFrame with date, y_true, y_pred columns
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    dates = pd.to_datetime(predictions_df["date"])
    y_true = predictions_df["y_true"] * 100
    y_pred = predictions_df["y_pred"] * 100
    
    # Plot 1: Time series
    ax1 = axes[0, 0]
    ax1.plot(dates, y_true, label="Actual", linewidth=1.5, color="#2E86AB")
    ax1.plot(dates, y_pred, label="Predicted", linewidth=1.5, color="#F18F01", alpha=0.8)
    ax1.set_ylabel("Hedge Weight (%)")
    ax1.set_title("Predicted vs Actual Hedge Weight Over Time")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Plot 2: Scatter
    ax2 = axes[0, 1]
    ax2.scatter(y_true, y_pred, alpha=0.6, s=40, color="#2E86AB")
    max_val = max(y_true.max(), y_pred.max())
    ax2.plot([0, max_val], [0, max_val], 'r--', label="Perfect prediction")
    ax2.set_xlabel("Actual Hedge Weight (%)")
    ax2.set_ylabel("Predicted Hedge Weight (%)")
    ax2.set_title("Scatter: Predicted vs Actual")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Residuals over time
    ax3 = axes[1, 0]
    residuals = y_pred - y_true
    colors = ["red" if r > 0 else "green" for r in residuals]
    ax3.bar(dates, residuals, color=colors, alpha=0.7, width=20)
    ax3.axhline(y=0, color="black", linewidth=0.5)
    ax3.set_ylabel("Prediction Error (%)")
    ax3.set_title("Residuals Over Time")
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    # Plot 4: Residual distribution
    ax4 = axes[1, 1]
    ax4.hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax4.axvline(x=0, color='red', linestyle='--', label=f'Mean: {residuals.mean():.3f}')
    ax4.set_xlabel("Prediction Error (%)")
    ax4.set_ylabel("Frequency")
    ax4.set_title("Distribution of Residuals")
    ax4.legend()
    
    if title is None:
        title = f"XGBoost Hedge Weight Predictions ({len(predictions_df)} samples)"
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(feature_importance: pd.Series, title: str = None) -> None:
    """
    Plot feature importance.
    
    Args:
        feature_importance: Series with feature names as index
        title: Optional custom title
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort and plot
    importance = feature_importance.sort_values(ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(importance)))
    
    ax.barh(importance.index, importance.values, color=colors)
    ax.set_xlabel("Importance (averaged across splits)")
    ax.set_title(title or "XGBoost Feature Importance")
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()

