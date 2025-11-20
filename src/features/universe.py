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

        # 1. Extract required tables
        options = data["opprcd"].copy()
        spots = (
            data["secprd"][["date", "close"]]
            .copy()
            .rename(columns={"close": "spot_price"})
        )
        rates = data["zerocd"].copy()
        forwards = data["fwdprd"].copy()

        # 2. Merge Spot Prices
        print("Merging spot prices...")
        df = pd.merge(options, spots, on="date", how="inner")

        # 3. Basic Hygiene Filters
        df = self._apply_hard_filters(df)

        # 4. Geometric Construction (OTM Split)
        df = self._filter_otm_and_geometry(df)

        if df.empty:
            print("WARNING: Universe is empty after Geometric Filters. Stopping.")
            return df

        # 5. Merge Forward Prices
        df = self._merge_forwards(df, forwards)

        # 6. Rate Interpolation
        df = self._interpolate_rates(df, rates)

        # 7. Final Calculations
        df = self._calculate_financial_features(df)

        print(f"Final Universe: {len(df):,} rows")
        return df

    @staticmethod
    def _apply_hard_filters(df: pd.DataFrame) -> pd.DataFrame:
        """Removes ghost data and arbitrage violations."""
        initial = len(df)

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

        # Standard OptionMetrics Scaling Fix
        df["strike_price"] = df["strike_price"] / 1000.0

        # Time to Maturity
        df["days_to_maturity"] = (df["exdate"] - df["date"]).dt.days
        df["T"] = df["days_to_maturity"] / 365.0

        # Filter: 7 days to 1 year
        mask_term = (df["days_to_maturity"] >= 7) & (df["days_to_maturity"] <= 365)

        # Moneyness (K/S)
        df["simple_moneyness"] = df["strike_price"] / df["spot_price"]

        # 0.7 to 1.3 is standard
        mask_money_bounds = (df["simple_moneyness"] >= 0.7) & (
            df["simple_moneyness"] <= 1.3
        )

        # OTM Logic: Put (K < S), Call (K > S)
        mask_otm_put = (df["cp_flag"] == "P") & (df["strike_price"] < df["spot_price"])
        mask_otm_call = (df["cp_flag"] == "C") & (df["strike_price"] > df["spot_price"])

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

        # Ensure types match for merge
        fwd_clean["date"] = pd.to_datetime(fwd_clean["date"])
        fwd_clean["exdate"] = pd.to_datetime(fwd_clean["exdate"])
        df["date"] = pd.to_datetime(df["date"])
        df["exdate"] = pd.to_datetime(df["exdate"])

        df = pd.merge(df, fwd_clean, on=["date", "exdate"], how="inner")

        dropped = initial - len(df)
        if dropped > 0:
            print(f"Dropped {dropped:,} rows due to missing Forward Prices.")

        return df

    @staticmethod
    def _interpolate_rates(df: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
        print("Interpolating Risk-Free Rates (Yield Curve)...")
        df["risk_free_rate"] = np.nan
        unique_dates = df["date"].unique()
        rates = rates.sort_values(["date", "days"])

        # Pre-filter rates to only include relevant dates for speed
        rates = rates[rates["date"].isin(unique_dates)]

        for current_date in tqdm(unique_dates, desc="Yield Curves"):
            day_rates = rates[rates["date"] == current_date]
            if len(day_rates) < 2:
                continue

            f = interp1d(
                day_rates["days"],
                day_rates["rate"] / 100.0,
                kind="linear",
                fill_value="extrapolate",
            )

            mask = df["date"] == current_date
            df.loc[mask, "risk_free_rate"] = f(df.loc[mask, "days_to_maturity"])

        return df.dropna(subset=["risk_free_rate"])

    @staticmethod
    def _calculate_financial_features(df: pd.DataFrame) -> pd.DataFrame:
        # M = ln(K / F)
        df["log_moneyness"] = np.log(df["strike_price"] / df["market_forward_price"])
        return df
