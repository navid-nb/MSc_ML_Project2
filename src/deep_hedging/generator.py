import numpy as np
import pandas as pd
from tqdm import tqdm

from src.optimization.pricer import ScenarioPricer
from src.simulation.heston import HestonSimulator


class DeepHedgeDataset:
    """
    Generates synthetic market episodes for training the Deep Hedging Agent.

    Each episode consists of:
    - Spot Price Path (S_t)
    - Option Price Path (P_t)
    - Implied Volatility Path (IV_t)
    - Time to Maturity (T-t)
    """

    def __init__(
        self,
        regime_df: pd.DataFrame,
        price_history: pd.DataFrame,
        regime_stats: pd.DataFrame,
    ):

        # Initialize Engines
        self.sim = HestonSimulator()
        self.sim.calibrate(regime_df, price_history)

        self.pricer = ScenarioPricer(regime_stats)

        # Store context for start conditions
        self.last_regime = regime_df.iloc[-1]["regime_desc"]
        self.last_vol = regime_df.iloc[-1]["rvol"]
        self.last_price = price_history["close"].iloc[-1]

    def generate(
        self,
        n_episodes: int = 5000,
        days: int = 21,
        strike_moneyness: float = 0.95,
        mu: float = 0.08,
    ):

        print(
            f"\n{'='*60}\nGENERATING DEEP HEDGING DATASET ({n_episodes} Episodes)\n{'='*60}"
        )

        # 1. Simulate Heston Paths
        paths_S, paths_vol = self.sim.run(
            self.last_price,
            self.last_vol,
            self.last_regime,
            days=days,
            n_sims=n_episodes,
            mu=mu,
        )

        # 2. Price the Hedge Instrument (Put Option)
        K = self.last_price * strike_moneyness

        paths_Put = np.zeros_like(paths_S)
        T_start = days / 365.0

        print("Pricing options along paths...")
        for t in tqdm(range(days + 1), desc="Pricing Steps"):
            days_rem = days - t
            T_rem = days_rem / 365.0

            S_t = paths_S[:, t]
            vol_t = paths_vol[:, t]

            if days_rem == 0:
                prices = np.maximum(K - S_t, 0)
            else:
                dummy_S = S_t.reshape(-1, 1)
                dummy_v = vol_t.reshape(-1, 1)

                # Price using the Scenario Pricer (horizon_days=0 for immediate pricing)
                prices = self.pricer.price_puts_on_paths(
                    dummy_S,
                    dummy_v,
                    [K],
                    self.last_regime,
                    time_to_expiry_start=T_rem,
                    horizon_days=0,
                )[:, 0]

            paths_Put[:, t] = prices

        # 3. Package into Dataset
        # Output shape: (n_episodes, days+1, 4)
        dataset = []
        time_grid = np.linspace(T_start, 0, days + 1)

        for i in range(n_episodes):
            episode_data = np.stack(
                [paths_S[i, :], paths_Put[i, :], paths_vol[i, :], time_grid], axis=1
            )

            dataset.append(episode_data)

        print("Dataset Generation Complete.")
        return np.array(dataset)
