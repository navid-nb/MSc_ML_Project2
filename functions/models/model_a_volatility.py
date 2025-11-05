"""
Model A: 30-day forward realized volatility forecaster.

Classes:
- VolatilityForecaster(XGBRegressor wrapper)

Functions:
- train_model_a(X_train, y_train, hyperparams) → model
- predict_volatility(model, X_test) → predictions
- cross_validate_model_a(X, y, n_folds=5) → cv_scores
"""