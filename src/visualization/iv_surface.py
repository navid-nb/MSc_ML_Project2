import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge


def plot_iv_surface_fit(universe: pd.DataFrame, date_str: str):
    """Visualizes the fitted IV surface vs Actuals for a specific date."""

    # filter for date
    df = universe[universe["date"] == date_str].copy()

    if df.empty:
        print(f"No data for {date_str}")
        return

    # prepare data
    df["log_iv"] = np.log(df["impl_volatility"])
    df["M"] = df["log_moneyness"]
    df["M2"] = df["M"] ** 2
    df["T"] = df["T"]
    df["MT"] = df["M"] * df["T"]
    weights = 1.0 / (df["best_offer"] - df["best_bid"]).replace(0, 0.01)

    # fit model
    X = df[["M", "M2", "T", "MT"]]
    y = df["log_iv"]

    model = BayesianRidge(fit_intercept=True)
    model.fit(X, y, sample_weight=weights)

    # predict
    df["predicted_log_iv"] = model.predict(X)
    df["predicted_iv"] = np.exp(df["predicted_log_iv"])

    maturities = df["days_to_maturity"].unique()

    # 3 maturities: Short, Med, Long
    selected_mats = [
        min(maturities, key=lambda x: abs(x - 30)),
        min(maturities, key=lambda x: abs(x - 90)),
        min(maturities, key=lambda x: abs(x - 180)),
    ]

    plt.figure(figsize=(12, 6))

    colors = ["r", "g", "b"]
    for i, mat in enumerate(set(selected_mats)):
        subset = df[df["days_to_maturity"] == mat].sort_values("M")
        c = colors[i % 3]

        plt.scatter(
            subset["M"],
            subset["impl_volatility"],
            alpha=0.4,
            label=f"Actual {mat}d",
            color=c,
            s=10,
        )
        plt.plot(
            subset["M"],
            subset["predicted_iv"],
            label=f"Model {mat}d",
            color=c,
            linestyle="--",
        )

    plt.title(f"IV Surface Fit: {date_str}")
    plt.xlabel("Log Moneyness (M)")
    plt.ylabel("Implied Volatility")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print(f"Beta0: {model.intercept_:.4f}")
    print(f"Beta1 (Skew): {model.coef_[0]:.4f}")
    print(f"Beta2 (Smile): {model.coef_[1]:.4f}")
