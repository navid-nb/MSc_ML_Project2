import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def simple_regression_model(target_col, feature_cols, train_df, test_df):
    """
    Train a Linear Regression model using pre-split train/test data.

    Parameters:
    -----------
    target_col : str
        Name of the target column
    feature_cols : list, optional
        List of feature column names. If None, uses all columns except target
    train_df : DataFrame
        Training dataframe
    test_df : DataFrame
        Test dataframe

    Returns:
    --------
    dict : Dictionary containing model, data, metrics, and predictions
    """

    # Extract features and target from train set
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Extract features and target from test set
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "train_r2": r2_score(y_train, y_train_pred),
        "test_r2": r2_score(y_test, y_test_pred),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
        "train_mae": mean_absolute_error(y_train, y_train_pred),
        "test_mae": mean_absolute_error(y_test, y_test_pred),
    }

    # Print results
    print(f"\n{'='*60}")
    print("Model: Linear Regression")
    print(f"Target: {target_col}")
    print(f"Features: {len(feature_cols)} columns")
    print(f"{'='*60}")
    print("\nTraining Set:")
    print(f"  Samples: {len(X_train)}")
    print(f"  R² Score: {metrics['train_r2']:.4f}")
    print(f"  RMSE: {metrics['train_rmse']:.6f}")
    print(f"  MAE: {metrics['train_mae']:.6f}")
    print("\nTest Set:")
    print(f"  Samples: {len(X_test)}")
    print(f"  R² Score: {metrics['test_r2']:.4f}")
    print(f"  RMSE: {metrics['test_rmse']:.6f}")
    print(f"  MAE: {metrics['test_mae']:.6f}")
    print(f"{'='*60}\n")

    result = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "metrics": metrics,
        "feature_cols": feature_cols,
    }
    return result


def elasticnet_model(
    target_col,
    feature_cols,
    train_df,
    test_df,
    alpha=1.0,
    l1_ratio=0.5,
    max_iter=1000,
    random_state=42,
):
    """
    Train an ElasticNet Regression model using pre-split train/test data.

    Parameters:
    -----------
    target_col : str
        Name of the target column
    feature_cols : list
        List of feature column names
    train_df : DataFrame
        Training dataframe
    test_df : DataFrame
        Test dataframe
    alpha : float, default=1.0
        Regularization strength. Must be positive. Larger values = stronger regularization.
        Reasonable range: 0.01 to 10.0
    l1_ratio : float, default=0.5
        Mix ratio between L1 and L2 regularization.
        - l1_ratio=0: Ridge (L2 only)
        - l1_ratio=1: Lasso (L1 only)
        - 0 < l1_ratio < 1: ElasticNet (mix of both)
    max_iter : int, default=1000
        Maximum number of iterations
    random_state : int, default=42
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary containing model, data, metrics, predictions, and feature info
    """

    # Extract features and target from train set
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Extract features and target from test set
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    # Train ElasticNet model
    model = ElasticNet(
        alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter, random_state=random_state
    )
    model.fit(X_train, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "train_r2": r2_score(y_train, y_train_pred),
        "test_r2": r2_score(y_test, y_test_pred),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
        "train_mae": mean_absolute_error(y_train, y_train_pred),
        "test_mae": mean_absolute_error(y_test, y_test_pred),
    }

    # Feature analysis
    coef_df = pd.DataFrame({"feature": feature_cols, "coefficient": model.coef_})

    # Features with non-zero coefficients (selected by model)
    selected_features = coef_df[coef_df["coefficient"] != 0].copy()
    selected_features = selected_features.sort_values(
        "coefficient", key=abs, ascending=False
    )

    # Features with zero coefficients (removed by model)
    removed_features = coef_df[coef_df["coefficient"] == 0]["feature"].tolist()

    # Print results
    print(f"\n{'='*60}")
    print("Model: ElasticNet Regression")
    print(f"Target: {target_col}")
    print(f"Hyperparameters: alpha={alpha}, l1_ratio={l1_ratio}")
    print(f"{'='*60}")
    print("\nFeature Selection:")
    print(f"  Total features: {len(feature_cols)}")
    print(f"  Selected features: {len(selected_features)}")
    print(f"  Removed features: {len(removed_features)}")

    if removed_features:
        print("\n  Features removed by ElasticNet:")
        for feat in removed_features:
            print(f"    - {feat}")

    print("\nTraining Set:")
    print(f"  Samples: {len(X_train)}")
    print(f"  R² Score: {metrics['train_r2']:.4f}")
    print(f"  RMSE: {metrics['train_rmse']:.6f}")
    print(f"  MAE: {metrics['train_mae']:.6f}")
    print("\nTest Set:")
    print(f"  Samples: {len(X_test)}")
    print(f"  R² Score: {metrics['test_r2']:.4f}")
    print(f"  RMSE: {metrics['test_rmse']:.6f}")
    print(f"  MAE: {metrics['test_mae']:.6f}")
    print(f"{'='*60}")

    # Print top 10 most important features
    if len(selected_features) > 0:
        print(f"\nTop {min(10, len(selected_features))} Most Important Features:")
        for idx, row in selected_features.head(10).iterrows():
            print(f"  {row['feature']}: {row['coefficient']:.6f}")
    print()

    result = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "metrics": metrics,
        "feature_cols": feature_cols,
        "selected_features": selected_features,
        "removed_features": removed_features,
        "feature_importance": coef_df.sort_values(
            "coefficient", key=abs, ascending=False
        ),
    }
    return result


def _train_xgboost(X_train, y_train, X_val, y_val, params, early_stopping_rounds=20):
    """
    Trains an XGBoost regressor on a single fold and returns validation predictions and the fitted model.

    Args:
        X_train (pandas.DataFrame or numpy.ndarray): Feature matrix for the training set.
        y_train (pandas.Series or numpy.ndarray): Target vector for the training set.
        X_val (pandas.DataFrame or numpy.ndarray): Feature matrix for the validation set.
        y_val (pandas.Series or numpy.ndarray): Target vector for the validation set.
        params (dict): Dictionary of hyperparameters for XGBRegressor (excluding early_stopping_rounds).
        early_stopping_rounds (int, optional): Number of rounds with no improvement to wait before stopping. Defaults to 20.

    Returns:
        tuple:
            - y_pred (numpy.ndarray): Predictions on the validation set.
            - model (xgboost.XGBRegressor): The fitted XGBoost regressor model.

    Example:
        >>> y_pred, model = train_xgboost_fold(X_tr, y_tr, X_val, y_val, params)
    """
    model = xgb.XGBRegressor(**params, early_stopping_rounds=early_stopping_rounds)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    y_pred = model.predict(X_val)
    return y_pred, model


def _optuna_xgb_objective(
    trial, X_train, y_train, cv_splits, random_state, early_stopping_rounds=20
):
    """
    Optuna objective function for XGBoost hyperparameter tuning using sliding-window time series cross-validation.

    Args:
        trial (optuna.Trial): Current Optuna trial object.
        X_train (pandas.DataFrame): Feature matrix for training data
        y_train (pandas.Series or np.ndarray): Target vector for training data
        cv_splits (int): Number of sliding window cross-validation splits
        random_state (int): Random state for reproducibility

    Returns:
        float: Mean validation RMSE across all CV folds (lower is better)
    """
    # Suggest hyperparameters for XGBoost from valid ranges
    params = {
        "objective": "reg:squarederror",  # Regression task using squared error loss
        "eval_metric": "rmse",  # Evaluate RMSE during training
        "max_depth": trial.suggest_int("max_depth", 3, 30),  # Maximum tree depth
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.5, log=True
        ),  # Step size
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 1000
        ),  # Trees (boosting rounds)
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),  # Fraction of rows per tree
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),  # Fraction of columns per tree
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 10
        ),  # Minimum sum of weights for child split
        "gamma": trial.suggest_float(
            "gamma", 0.0, 0.5
        ),  # Minimum loss reduction for a split
        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0.0, 1.0
        ),  # L1 regularization term
        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.0, 1.0
        ),  # L2 regularization term
        "random_state": random_state,  # For reproducibility
        "n_jobs": -1,  # Use all CPU cores
    }

    # Create sliding window (fixed-size) time series cross-validator
    window_size = int(
        len(y_train) * 0.4
    )  # Uses last 40% of available samples each fold
    tscv = TimeSeriesSplit(n_splits=cv_splits, max_train_size=window_size)

    cv_scores = []
    for train_idx, val_idx in tscv.split(X_train):
        # Split train and validation indices for this fold
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        # Train on rolling window, validate on next period
        y_pred, _ = _train_xgboost(
            X_tr, y_tr, X_val, y_val, params, early_stopping_rounds
        )
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))  # Compute validation RMSE
        cv_scores.append(rmse)

    # Return the mean RMSE across all folds — this is minimized by Optuna
    return np.mean(cv_scores)


def xgboost_model(
    target_col,
    feature_cols,
    train_df,
    test_df,
    n_trials=50,
    cv_splits=5,
    random_state=42,
    early_stopping_rounds=20,
    verbose=True,
):
    """
    Tune and train an XGBoost regression model using Bayesian optimization (Optuna) and sliding-window time series cross-validation.

    This function automates hyperparameter tuning with Optuna, searching for the best combination of XGBoost settings using rolling window cross-validation.
    The best hyperparameters are then used to fit a final model on whole training data and evaluate its performance on test data.
    Feature importance and key metrics are reported for diagnostics.

    Args:
        target_col (str): The name of the column in the data containing the regression target.
        feature_cols (list of str): The column names to use as predictors/features.
        train_df (pd.DataFrame): DataFrame with training data (features + target).
        test_df (pd.DataFrame): DataFrame with test data (features + target).
        n_trials (int, optional): Number of Optuna trials for hyperparameter search. Defaults to 50.
        cv_splits (int, optional): Number of sliding window CV splits. Defaults to 5.
        random_state (int, optional): Seed for reproducibility. Defaults to 42.
        early_stopping_rounds (int, optional): Number of rounds with no improvement before halting (final fit and CV). Defaults to 20.
        verbose (bool, optional): Whether to print tuning and training progress. Defaults to True.

    Returns:
        dict: A dictionary containing:
            - 'model' (xgboost.XGBRegressor): The trained XGBoost model.
            - 'X_train', 'X_test' (pd.DataFrame): Feature data for training and test sets.
            - 'y_train', 'y_test' (pd.Series): Target data for training and test sets.
            - 'y_train_pred', 'y_test_pred' (np.ndarray): Model predictions for train and test sets.
            - 'metrics' (dict): Dictionary of regression metrics for train/test sets.
            - 'feature_cols' (list): Names of features used.
            - 'feature_importance' (pd.DataFrame): Sorted importance values for each feature.
            - 'best_params' (dict): Best hyperparameters found by Optuna.
            - 'study' (optuna.Study): The full Optuna study object, for analysis.
    """
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    def optuna_objective(trial):
        return _optuna_xgb_objective(trial, X_train, y_train, cv_splits, random_state)

    print(f"\n{'='*60}")
    print("XGBoost Hyperparameter Tuning with Optuna")
    print(f"Trials: {n_trials} | CV Folds: {cv_splits}")
    print(f"{'='*60}\n")

    optuna.logging.set_verbosity(
        optuna.logging.INFO if verbose else optuna.logging.WARNING
    )
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(optuna_objective, n_trials=n_trials, show_progress_bar=verbose)

    best_params = study.best_params
    best_params.update(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "random_state": random_state,
            "n_jobs": -1,
        }
    )
    print(f"\n{'='*60}")
    print("Best Hyperparameters Found:")
    print(f"{'='*60}")
    for param, value in best_params.items():
        if param not in ["objective", "eval_metric", "random_state", "n_jobs"]:
            print(f"  {param}: {value}")
    print(f"\nBest CV RMSE: {study.best_value:.6f}")
    print(f"{'='*60}\n")

    # Train final model with best hyperparams
    y_test_pred, model = _train_xgboost(
        X_train, y_train, X_test, y_test, best_params, early_stopping_rounds
    )
    y_train_pred = model.predict(X_train)

    metrics = {
        "train_r2": r2_score(y_train, y_train_pred),
        "test_r2": r2_score(y_test, y_test_pred),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
        "train_mae": mean_absolute_error(y_train, y_train_pred),
        "test_mae": mean_absolute_error(y_test, y_test_pred),
    }

    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": model.feature_importances_}
    )
    importance_df = importance_df.sort_values("importance", ascending=False)

    print(f"{'='*60}")
    print("Final Model Performance")
    print(f"Target: {target_col}")
    print(f"Features: {len(feature_cols)}")
    print(f"{'='*60}")
    print("\nTraining Set:")
    print(f"  Samples: {len(X_train)}")
    print(f"  R² Score: {metrics['train_r2']:.4f}")
    print(f"  RMSE: {metrics['train_rmse']:.6f}")
    print(f"  MAE: {metrics['train_mae']:.6f}")
    print("\nTest Set:")
    print(f"  Samples: {len(X_test)}")
    print(f"  R² Score: {metrics['test_r2']:.4f}")
    print(f"  RMSE: {metrics['test_rmse']:.6f}")
    print(f"  MAE: {metrics['test_mae']:.6f}")
    print(f"{'='*60}\n")

    print("Top 10 Most Important Features:")
    for idx, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.6f}")
    print()

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
        "metrics": metrics,
        "feature_cols": feature_cols,
        "feature_importance": importance_df,
        "best_params": best_params,
        "study": study,
    }
