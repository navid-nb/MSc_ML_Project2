import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm


class UniverseSelector:
    """
    Selects the universe of options for Surface Modeling.

    Logic:
    1. Filters for Liquidity (Volume, OI).
    2. Enforces No-Arbitrage (Bid < Ask).
    3. Normalizes Strike Prices (Standard OptionMetrics /1000 scaling).
    4. Splits Universe: Uses OTM Puts (K < S) and OTM Calls (K > S).
    5. Merges Market-Implied Forward Prices (fwdprd).
    6. Interpolates Risk-Free Rates (zerocd).
    """

    def run(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        print(f"\n{'=' * 60}\nCONSTRUCTING UNIVERSE\n{'=' * 60}")

        # 1. extract required tables
        options = data["opprcd"].copy()
        spots = (
            data["secprd"][["date", "close"]]
            .copy()
            .rename(columns={"close": "spot_price"})
        )
        rates = data.get("zerocd", pd.DataFrame()).copy()
        forwards = data.get("fwdprd", pd.DataFrame()).copy()

        # 2. merge Spot Prices
        options["date"] = pd.to_datetime(options["date"])
        spots["date"] = pd.to_datetime(spots["date"])
        df = pd.merge(options, spots, on="date", how="inner")

        # 3. Calculate Geometry (Days to Maturity) ONCE here
        # This prevents logic duplication in surface.py
        df["exdate"] = pd.to_datetime(df["exdate"])
        df["days_to_maturity"] = (df["exdate"] - df["date"]).dt.days

        # 4. Merge Forward Prices
        df = self._merge_forwards(df, forwards)

        # 5. Filters
        df = self._apply_hard_filters(df)

        # 6. Geometric Construction (OTM Split & Scaling)
        df = self._filter_otm_and_geometry(df)

        # 7. Rate Interpolation (Required for BS Inversion)
        df = self._interpolate_rates(df, rates)

        print(f"Final Universe: {len(df):,} rows")
        return df

    @staticmethod
    def _apply_hard_filters(df: pd.DataFrame) -> pd.DataFrame:
        """Removes ghost data and arbitrage violations."""
        initial = len(df)

        # if "volume" not in df.columns:
        #     df["volume"] = 1
        # if "open_interest" not in df.columns:
        #     df["open_interest"] = 1

        mask_liq = (df["volume"] > 0) & (df["open_interest"] > 0)
        mask_price = (df["best_bid"] > 0) & (df["best_offer"] > 0)
        mask_arb = df["best_bid"] < df["best_offer"]
        mask_iv = df["impl_volatility"] > 0

        df = df[mask_liq & mask_price & mask_arb & mask_iv].copy()

        dropped = initial - len(df)
        print(f"Dropped {dropped:,} rows due to liquidity/arb filters.")
        return df

    @staticmethod
    def _filter_otm_and_geometry(df: pd.DataFrame) -> pd.DataFrame:
        """Keeps only OTM options and valid maturities."""
        initial = len(df)

        # standard OptionMetrics scaling fix
        df["strike_price"] = df["strike_price"] / 1000.0

        # Filter: 7 days to 1.5 years (Avoids microstructure noise < 7d)
        mask_term = (df["days_to_maturity"] >= 7) & (df["days_to_maturity"] <= 550)

        # Simple Moneyness (K/F) for Data Cleaning only
        df["simple_moneyness"] = df["strike_price"] / df["market_forward_price"]
        mask_money_bounds = (df["simple_moneyness"] >= 0.5) & (
            df["simple_moneyness"] <= 2.0
        )

        # OTM Logic: Put (K < F), Call (K > F)
        mask_otm_put = (df["cp_flag"] == "P") & (
            df["strike_price"] < df["market_forward_price"]
        )
        mask_otm_call = (df["cp_flag"] == "C") & (
            df["strike_price"] > df["market_forward_price"]
        )

        df = df[mask_term & mask_money_bounds & (mask_otm_put | mask_otm_call)].copy()

        dropped = initial - len(df)
        print(f"Dropped {dropped:,} rows (Maturity/Moneyness/OTM Logic).")
        return df

    @staticmethod
    def _merge_forwards(df: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
        print("Merging Market-Implied Forward Prices...")
        initial = len(df)

        fwd_clean = forwards[["date", "expiration", "forwardprice"]].copy()
        fwd_clean = fwd_clean.rename(
            columns={"expiration": "exdate", "forwardprice": "market_forward_price"}
        )

        fwd_clean["date"] = pd.to_datetime(fwd_clean["date"])
        fwd_clean["exdate"] = pd.to_datetime(fwd_clean["exdate"])

        df = pd.merge(df, fwd_clean, on=["date", "exdate"], how="inner")

        dropped = initial - len(df)
        if dropped > 0:
            print(f"Dropped {dropped:,} rows due to missing Forward Prices.")

        return df

    @staticmethod
    def _interpolate_rates(df: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
        print("Interpolating Risk-Free Rates (Yield Curve)...")
        df["risk_free_rate"] = np.nan
        rates["date"] = pd.to_datetime(rates["date"])
        unique_dates = df["date"].unique()
        rates = rates.sort_values(["date", "days"])

        # pre-filter rates to only include relevant dates for speed
        rates = rates[rates["date"].isin(unique_dates)]

        for current_date in tqdm(unique_dates, desc="Yield Curves"):
            day_rates = rates[rates["date"] == current_date]
            if len(day_rates) < 2:
                continue

            # Linear interpolation of the yield curve
            f = interp1d(
                day_rates["days"],
                day_rates["rate"] / 100.0,
                kind="linear",
                fill_value="extrapolate",
            )

            mask = df["date"] == current_date
            df.loc[mask, "risk_free_rate"] = f(df.loc[mask, "days_to_maturity"])

        # df["risk_free_rate"] = df["risk_free_rate"].fillna(0.0)
        return df


if __name__ == "__main__":
    from src.data.coverage import Coverage
    from src.data.pipeline import DataPipeline

    np.random.seed(42)

    # 1. load data
    raw_data = DataPipeline().run(
        ticker="SPY", start_date="2019-01-01", end_date="2019-03-01", mode="last"
    )

    # 2. clean data
    cleaned_dict = Coverage().run(raw_data)

    # 3. universe selection
    selector = UniverseSelector()
    universe_df = selector.run(cleaned_dict)
