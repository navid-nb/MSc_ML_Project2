import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.deep_hedging.generator import DeepHedgeDataset


def evaluate_agent(
    model_path: str,
    regime_df: pd.DataFrame,
    price_history: pd.DataFrame,
    regime_stats: pd.DataFrame,
    n_test_episodes: int = 2000,
    static_strike_moneyness: float = 0.98,
    static_weight: float = 0.006,
):
    print(f"\n{'='*60}\nEVALUATING: DEEP AGENT VS BENCHMARKS\n{'='*60}")

    # 1. Load Model
    model = PPO.load(model_path)

    # 2. Generate Test Data
    print(f"Generating Test Episodes (Strike={static_strike_moneyness:.2f})...")
    generator = DeepHedgeDataset(regime_df, price_history, regime_stats)

    # FIX: Use the specific strike from the Convex Opt results
    test_data = generator.generate(
        n_episodes=n_test_episodes, days=21, strike_moneyness=static_strike_moneyness
    )

    # 3. Simulation Loop
    unhedged_pnl = []
    static_pnl = []
    deep_pnl = []
    deep_turnover = []

    print("Running Simulations...")
    for i in range(n_test_episodes):
        episode = test_data[i]

        S_0 = episode[0, 0]
        S_T = episode[-1, 0]
        unhedged_pnl.append(S_T - S_0)

        # static hedge (benchmark)
        P_0 = episode[0, 1]
        P_T = episode[-1, 1]

        # Use the optimal weight found in Convex Optimization
        hedge_ratio_static = (static_weight * S_0) / P_0
        static_val = (S_T - S_0) + hedge_ratio_static * (P_T - P_0)
        static_pnl.append(static_val)

        # deep agent (dynamic)
        cash = 0.0
        hedge_ratio = 0.0
        cost_bps = 0.01
        turnover = 0.0

        # Initial Observation
        # FIX: Pass the correct strike moneyness to helper
        obs = _get_obs(episode, 0, hedge_ratio, static_strike_moneyness)

        for t in range(len(episode) - 1):
            action, _ = model.predict(obs, deterministic=True)
            delta_h = action[0]

            # Trading Physics
            current_P = episode[t, 1]
            trade_val = abs(delta_h) * current_P
            cost = trade_val * cost_bps

            cash -= delta_h * current_P + cost
            hedge_ratio += delta_h
            turnover += abs(delta_h)

            # Next Observation
            obs = _get_obs(episode, t + 1, hedge_ratio, static_strike_moneyness)

        # Settlement
        final_P = episode[-1, 1]
        cash += hedge_ratio * final_P

        deep_val = (S_T - S_0) + cash
        deep_pnl.append(deep_val)
        deep_turnover.append(turnover)

    # 4. Metrics
    results = pd.DataFrame(
        {"Unhedged": unhedged_pnl, "Static": static_pnl, "Deep_Agent": deep_pnl}
    )

    print("\nPerformance Summary (21-Day PnL per $1 Invested):")
    summary = results.describe().T
    summary["CVaR_95"] = results.apply(lambda x: np.percentile(x, 5))

    # Reorder columns for readability
    print(summary[["mean", "std", "CVaR_95", "min", "max"]])

    print(f"\nAvg Deep Agent Turnover: {np.mean(deep_turnover):.4f} units")

    # Visualization
    plt.figure(figsize=(10, 6))
    # Bins centered around 0
    bins = np.linspace(min(results.min()), max(results.max()), 50)

    plt.hist(
        results["Unhedged"],
        bins=bins,
        alpha=0.4,
        label="Unhedged",
        color="gray",
        density=True,
    )
    plt.hist(
        results["Static"],
        bins=bins,
        alpha=0.4,
        label="Static (Benchmark)",
        color="blue",
        density=True,
    )
    plt.hist(
        results["Deep_Agent"],
        bins=bins,
        alpha=0.4,
        label="Deep Agent (RL)",
        color="red",
        density=True,
    )

    plt.axvline(x=0, color="k", linestyle="--", alpha=0.5)
    plt.title(f"PnL Distribution (Strike: {static_strike_moneyness:.0%})")
    plt.xlabel("PnL ($)")
    plt.ylabel("Density")
    plt.legend()
    plt.show()


def _get_obs(episode, t, h_ratio, strike_moneyness):
    """
    Reconstructs the observation vector for the agent.
    Must match the logic in HedgingEnv._get_obs exactly.
    """
    S_t = episode[t, 0]
    S_0 = episode[0, 0]

    K = S_0 * strike_moneyness

    log_moneyness = np.log(S_t / K) if S_t > 0 else 0.0
    vol = episode[t, 2]
    time = episode[t, 3]

    return np.array([log_moneyness, vol, time, h_ratio], dtype=np.float32)
