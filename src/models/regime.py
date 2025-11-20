import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler


class RegimeDetector:
    """
    Identifies Market Regimes (Hidden States) using a Gaussian HMM.

    Inputs:
      - Realized Volatility (Current Pain)
      - Beta0 (Implied Level / Future Fear)
      - Beta1 (Implied Skew / Crash Demand)

    Outputs:
      - Discrete State (0, 1, 2) where 2 is highest risk.
    """

    def run(
        self, surface_betas: pd.DataFrame, rv_data: pd.DataFrame, n_states: int = 3
    ) -> pd.DataFrame:
        print(f"\n{'=' * 60}\nDETECTING MARKET REGIMES (HMM)\n{'=' * 60}")

        # 1. merge data
        df = self._merge_data(surface_betas, rv_data)

        # 2. prepare features (scale)
        X, scaler = self._prepare_features(df)

        # 3. train HMM
        model = self._train_hmm(X, n_states)

        # 4. Predict States
        df["state_raw"] = model.predict(X)

        # 5. sort states (low vol -> high vol)
        df = self._sort_states(df, model)

        # 6. stats & transition matrix
        self._print_regime_stats(df, model)

        return df

    @staticmethod
    def _merge_data(betas: pd.DataFrame, rv: pd.DataFrame) -> pd.DataFrame:
        """Inner join on Date."""
        betas["date"] = pd.to_datetime(betas["date"])
        rv["date"] = pd.to_datetime(rv["date"])

        df = pd.merge(betas, rv, on="date", how="inner")
        return df.sort_values("date").reset_index(drop=True)

    @staticmethod
    def _prepare_features(df: pd.DataFrame):
        """
        Selects features and normalizes them.
        Order matters for interpreting model.means_:
        Idx 0: Beta0
        Idx 1: Beta1
        Idx 2: RVol
        """
        features = df[["beta0", "beta1", "rvol"]].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(features)

        return X_scaled, scaler

    @staticmethod
    def _train_hmm(X: np.ndarray, n_states: int) -> GaussianHMM:
        print(f"Training HMM with {n_states} states...")
        model = GaussianHMM(
            n_components=n_states, covariance_type="full", n_iter=100, random_state=42
        )
        model.fit(X)

        if model.monitor_.converged:
            print("Model Converged.")
        else:
            print("Warning: Model did not fully converge.")

        return model

    @staticmethod
    def _sort_states(df: pd.DataFrame, model: GaussianHMM) -> pd.DataFrame:
        """Maps raw HMM states to ordered regimes (0=Low, 1=Med, 2=High)."""
        vol_col_idx = 2
        state_means = model.means_[:, vol_col_idx]
        sorted_indices = np.argsort(state_means)

        # create mapping: {raw_state_id : ranked_regime_id}
        mapping = {raw_id: rank for rank, raw_id in enumerate(sorted_indices)}

        df["regime"] = df["state_raw"].map(mapping)

        # apply descriptive labels
        labels = ["Low Vol", "Med Vol", "High Vol/Crisis"]
        if len(mapping) == 3:
            df["regime_desc"] = df["regime"].apply(lambda x: labels[x])

        return df

    @staticmethod
    def _print_regime_stats(df: pd.DataFrame, model: GaussianHMM):
        print("\nRegime Statistics:")
        # calculate actual means (unscaled) from the dataframe
        stats = df.groupby("regime_desc")[["rvol", "beta0", "beta1"]].mean()
        counts = df["regime_desc"].value_counts()

        summary = pd.concat([counts.rename("days"), stats], axis=1).sort_index()
        print(summary)

        print("\nRegime Transition Matrix (Probability of S_t -> S_t+1):")

        tm = model.transmat_
        print(np.round(tm, 2))

        print("\nCheck Key Dates:")
        dates = ["2018-02-05", "2020-03-16", "2017-01-05"]
        for d in dates:
            row = df[df["date"] == d]
            if not row.empty:
                print(
                    f"{d}: {row['regime_desc'].values[0]} (RVol={row['rvol'].values[0]:.2f})"
                )
