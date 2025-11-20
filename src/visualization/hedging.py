import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_pnl_distribution(results: pd.DataFrame, strike_moneyness: float):
    """
    Plots the PnL distribution histograms with clear differentiation using step outlines.
    """
    plt.figure(figsize=(12, 7))

    # Determine bins spanning the full range
    min_val = min(results.min())
    max_val = max(results.max())
    bins = np.linspace(min_val, max_val, 80)

    # 1. Unhedged (Background Context) - Light Fill
    # This acts as the "Risk Landscape" we are trying to improve upon
    plt.hist(
        results["Unhedged"],
        bins=bins,
        alpha=0.3,
        label="Unhedged (Base)",
        color="gray",
        density=True,
        histtype="stepfilled",
        edgecolor="None",
    )

    # 2. Static Hedge (Benchmark) - Strong Blue Outline
    plt.hist(
        results["Static"],
        bins=bins,
        label="Static Hedge (Benchmark)",
        color="blue",
        density=True,
        histtype="step",
        linewidth=2.5,
    )

    # 3. Deep Agent (AI) - Strong Red Outline
    plt.hist(
        results["Deep_Agent"],
        bins=bins,
        label="Deep Agent (RL)",
        color="red",
        density=True,
        histtype="step",
        linewidth=2.5,
    )

    # Reference Line
    plt.axvline(
        x=0, color="black", linestyle="--", linewidth=1, alpha=0.7, label="Breakeven"
    )

    # Formatting
    plt.title(
        f"PnL Distribution Comparison (Strike: {strike_moneyness:.0%})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("PnL ($) per unit invested", fontsize=12)
    plt.ylabel("Probability Density", fontsize=12)
    plt.legend(loc="upper right", frameon=True, fontsize=10)
    plt.grid(True, alpha=0.2, linestyle=":")

    plt.tight_layout()
    plt.show()
