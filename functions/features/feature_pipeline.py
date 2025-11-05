"""
Master pipeline to generate all 19 features.

Functions:
- create_feature_matrix(start_date, end_date, ticker='SPX') → DataFrame
- validate_features(features_df) → bool
- save_features(features_df, filepath) → None
- load_features(filepath) → DataFrame
"""