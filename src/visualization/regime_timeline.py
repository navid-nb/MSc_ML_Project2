import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def plot_regime_timeline(
    regime_df: pd.DataFrame,
    price_col: str = "close",
    date_col: str = "date",
    regime_col: str = "regime_desc",
):
    """
    Plots the historical asset price colored by the identified market regime.

    Args:
        regime_df: DataFrame containing date, price, and regime labels.
        price_col: Name of the column containing the asset price (often 'close' or 'spot_price').
                   If not found, tries to find a suitable proxy.
        date_col: Name of the date column.
        regime_col: Name of the column with regime descriptions (e.g., 'Low Vol', 'Crisis').
    """

    # Data Prep: Ensure we have the price. regime_df usually has 'rvol', 'beta0', etc.
    # We might need to merge with price history if not present, but typically we pass the merged df.
    # If price_col is missing, we might need to handle it.
    # Assuming regime_df was created by merging betas, rv, and PRICES in the pipeline.
    # If not, we'll just plot RVol which is also interesting.

    df = regime_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)

    # Determine what to plot (Price or Volatility)
    y_col = price_col if price_col in df.columns else "rvol"
    y_label = "Asset Price ($)" if price_col in df.columns else "Realized Volatility"

    # Map regimes to colors
    # Standard scheme: Low=Green, Med=Yellow/Orange, High=Red
    unique_regimes = df[regime_col].unique()

    # Heuristic color mapping
    color_map = {}
    for r in unique_regimes:
        r_lower = r.lower()
        if "low" in r_lower:
            color_map[r] = "green"
        elif "high" in r_lower or "crisis" in r_lower:
            color_map[r] = "red"
        else:
            color_map[r] = "gold"  # Medium/Normal

    plt.figure(figsize=(15, 7))

    # We use a scatter plot for coloring points, or line segments.
    # Scatter is easier for discrete regimes.

    for regime in unique_regimes:
        subset = df[df[regime_col] == regime]
        plt.scatter(
            subset[date_col],
            subset[y_col],
            s=10,
            c=color_map.get(regime, "blue"),
            label=regime,
            alpha=0.6,
            edgecolors="none",
        )

    # Formatting
    plt.title(f"Market Regimes: {y_label} over Time", fontsize=16)
    plt.ylabel(y_label, fontsize=12)
    plt.xlabel("Date", fontsize=12)

    # Format X-axis dates
    plt.gca().xaxis.set_major_locator(mdates.YearLocator(2))  # Every 2 years
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.gcf().autofmt_xdate()

    plt.legend(markerscale=3)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()
