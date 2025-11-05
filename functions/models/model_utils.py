"""
Shared ML utilities.

Functions:
- perform_walk_forward_cv(X, y, model, n_splits=5) → scores
- tune_hyperparameters(X_train, y_train, param_grid) → best_params
- calculate_shap_values(model, X) → shap_values
- save_model(model, filepath) → None
- load_model(filepath) → model
"""