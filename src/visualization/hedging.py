import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_pnl_distribution(results: pd.DataFrame, strike_moneyness: float):
    """
    Plots the PnL distribution histograms for Unhedged, Static, and Deep strategies.
    """
    plt.figure(figsize=(10, 6))

    # Bins centered around 0, spanning the full range of data
    min_val = min(results.min())
    max_val = max(results.max())
    bins = np.linspace(min_val, max_val, 50)

    # Plot Unhedged
    plt.hist(
        results["Unhedged"],
        bins=bins,
        alpha=0.4,
        label="Unhedged",
        color="gray",
        density=True,
    )

    # Plot Static
    plt.hist(
        results["Static"],
        bins=bins,
        alpha=0.4,
        label="Static (Benchmark)",
        color="blue",
        density=True,
    )

    # Plot Deep Agent
    plt.hist(
        results["Deep_Agent"],
        bins=bins,
        alpha=0.4,
        label="Deep Agent (RL)",
        color="red",
        density=True,
    )

    # Add Reference Line and Labels
    plt.axvline(x=0, color="k", linestyle="--", alpha=0.5)
    plt.title(f"PnL Distribution (Strike: {strike_moneyness:.0%})")
    plt.xlabel("PnL ($)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
