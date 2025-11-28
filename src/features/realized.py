import numpy as np
import pandas as pd
from tqdm import tqdm


class RealizedVolCalculator:
    """
    Calculates Daily Realized Variance (RV) from High-Frequency 1-minute data.

    Method: Subsampled 5-minute Realized Variance.
    By averaging RV across 5 overlapping grids (offset by 1 min),
    we mitigate microstructure noise (bid-ask bounce) inherent in high-freq data.
    """

    def run(self, taq_data: pd.DataFrame) -> pd.DataFrame:
        print(f"\n{'=' * 60}\nCALCULATING REALIZED VOLATILITY (High-Freq)\n{'=' * 60}")

        # 1. filter market hours (9:30 - 16:00)
        df = self._filter_market_hours(taq_data)

        # 2. calculate log returns
        df = self._calculate_returns(df)

        # 3. compute daily RV (Subsampled)
        rv_df = self._compute_subsampled_rv(df)

        print(f"Realized Volatility Calculated: {len(rv_df)} days.")
        return rv_df

    @staticmethod
    def _filter_market_hours(df: pd.DataFrame) -> pd.DataFrame:
        """Keeps only standard trading hours to avoid pre-market noise."""
        df = df.copy()

        # extract time component
        t = df["datetime"].dt.time

        # 9:30 AM to 4:00 PM
        market_open = pd.to_datetime("09:30:00").time()
        market_close = pd.to_datetime("16:00:00").time()

        mask = (t >= market_open) & (t <= market_close)
        return df[mask].copy()

    @staticmethod
    def _calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
        """Calculates 1-minute log returns."""
        df = df.sort_values("datetime")

        # identify the date to group by (prevents overnight returns)
        df["date_only"] = df["datetime"].dt.date

        # log returns: ln(Pt / Pt-1)
        df["log_ret"] = df.groupby("date_only")["close"].transform(
            lambda x: np.log(x / x.shift(1))
        )

        # drop the first minute of each day (NaN return)
        return df.dropna(subset=["log_ret"])

    @staticmethod
    def _compute_subsampled_rv(df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes Subsampled 5-minute RV.

        Formula: RV_sub = (1 / K) * Sum( Rolling_K_min_Returns^2 )
        where K = 5 minutes.

        This is equivalent to calculating RV on 5 separate grids
        (starting at 9:30, 9:31, etc.) and averaging them.
        """
        results = []
        unique_dates = df["date_only"].unique()
        K = 5  # Subsampling window size

        for date in tqdm(unique_dates, desc="Computing RV"):
            day_data = df[df["date_only"] == date].reset_index(drop=True)

            # Need at least enough data to form a window
            if len(day_data) < 30:
                continue

            # 1. calculate rolling K-minute returns
            # The sum of K consecutive 1-min log returns = 1 K-min log return
            rolling_ret = day_data["log_ret"].rolling(window=K).sum()

            # 2. drop the initial NaNs created by rolling window
            rolling_ret = rolling_ret.dropna()

            # 3. calculate subsampled RV
            # sum of squares of ALL rolling returns, scaled by 1/K
            # the scaling factor (N / (N-K+1)) can be applied for small N bias,
            # but for full trading days (N=390), 1/K is sufficient.
            rv_subsampled = (rolling_ret**2).sum() / K

            # 4. annualize
            rvol = np.sqrt(rv_subsampled * 252)

            results.append(
                {
                    "date": pd.to_datetime(date),
                    "rv": rv_subsampled,
                    "rvol": rvol,
                }
            )

        return pd.DataFrame(results).sort_values("date").reset_index(drop=True)
