import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_regime_blocks(regime_df: pd.DataFrame, price_col: str = "close"):
    """
    Plots the asset price with background rectangles indicating the regime.
    Includes a 5-day rolling mode filter to remove single-day noise.
    """
    df = regime_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # smoothing (the "jitter" fix)
    unique_regimes = df["regime_desc"].unique()
    regime_to_int = {r: i for i, r in enumerate(unique_regimes)}
    int_to_regime = {i: r for i, r in enumerate(unique_regimes)}

    # apply integer mapping
    df["regime_int"] = df["regime_desc"].map(regime_to_int)

    # apply rolling mode on integers
    df["smooth_int"] = (
        df["regime_int"]
        .rolling(window=5)
        .apply(lambda x: pd.Series(x).mode()[0] if not x.empty else np.nan)
    )

    df["smooth_int"] = df["smooth_int"].bfill()

    # map back to strings
    df["smooth_regime"] = df["smooth_int"].map(int_to_regime)

    # identify blocks
    # find where the regime changes
    df["regime_change"] = df["smooth_regime"] != df["smooth_regime"].shift(1)

    # create blocks: (start date, end date, regime)
    blocks = []
    current_start = df["date"].iloc[0]
    current_regime = df["smooth_regime"].iloc[0]

    # iterate through changes
    change_indices = df[df["regime_change"]].index.tolist()
    change_indices.append(len(df))

    for idx in change_indices:
        if idx == 0:
            continue

        end_date = df["date"].iloc[idx - 1]

        blocks.append(
            {"start": current_start, "end": end_date, "regime": current_regime}
        )

        if idx < len(df):
            current_start = df["date"].iloc[idx]
            current_regime = df["smooth_regime"].iloc[idx]

    # plot
    fig, ax = plt.subplots(figsize=(15, 8))

    # plot price line
    ax.plot(df["date"], df[price_col], color="black", linewidth=1.5, label="SPY Price")
    ax.set_yscale("log")

    # define colors
    colors = {
        "Low Vol": "#d9f0a3",  # green
        "Med Vol": "#fecc5c",  # orange
        "High Vol/Crisis": "#fc4e2a",  # red
    }

    # add rectangles
    legend_added = set()

    for block in blocks:
        r_name = block["regime"]
        c = colors.get(r_name, "gray")

        # draw background rectangle
        ax.axvspan(block["start"], block["end"], color=c, alpha=0.5, lw=0)

        # add invisible line just for the legend entry
        if r_name not in legend_added:
            ax.plot([], [], color=c, label=r_name, linewidth=5, alpha=0.5)
            legend_added.add(r_name)

    # formatting
    ax.set_title("Market Regimes (Smoothed)", fontsize=16, fontweight="bold")
    ax.set_ylabel("Price (Log Scale)", fontsize=12)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
