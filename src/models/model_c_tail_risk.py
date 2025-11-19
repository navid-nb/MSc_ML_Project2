"""
Model C: Tail event binary classifier.

Classes:
- TailRiskClassifier(RandomForestClassifier wrapper)

Functions:
- create_tail_event_labels(df, threshold_vol, threshold_dd) → Series
- train_model_c(X_train, y_train, hyperparams) → model
- predict_tail_probability(model, X_test) → probabilities
- calibrate_probabilities(model, X_cal, y_cal) → calibrated_model
"""
