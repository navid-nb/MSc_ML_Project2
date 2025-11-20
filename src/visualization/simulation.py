import matplotlib.pyplot as plt
import numpy as np


def plot_simulation_paths(
    paths: np.ndarray,
    num_paths_to_plot: int = 100,
    title: str = "Monte Carlo Simulation Paths",
):
    """
    Plots a subset of simulated price paths to visualize the cone of uncertainty.

    Args:
        paths: Numpy array of shape (n_sims, n_days + 1) containing spot price paths.
        num_paths_to_plot: Number of random paths to visualize to avoid clutter.
        title: Title of the plot.
    """
    plt.figure(figsize=(12, 6))

    # 1. Plot individual paths (thin, transparent)
    # Select random indices
    n_sims, n_steps = paths.shape
    indices = np.random.choice(n_sims, min(n_sims, num_paths_to_plot), replace=False)

    time_grid = np.arange(n_steps)

    for idx in indices:
        plt.plot(time_grid, paths[idx, :], lw=1, alpha=0.3, color="steelblue")

    # 2. Plot the Mean Path (Thick, distinctive)
    mean_path = np.mean(paths, axis=0)
    plt.plot(time_grid, mean_path, lw=3, color="navy", label="Mean Path")

    # 3. Plot Quantiles (5th and 95th percentile - The "Funnel")
    q05 = np.percentile(paths, 5, axis=0)
    q95 = np.percentile(paths, 95, axis=0)

    plt.plot(
        time_grid,
        q05,
        lw=2,
        color="firebrick",
        linestyle="--",
        label="5th Percentile (Risk)",
    )
    plt.plot(
        time_grid,
        q95,
        lw=2,
        color="forestgreen",
        linestyle="--",
        label="95th Percentile (Upside)",
    )

    # Formatting
    plt.title(title, fontsize=14)
    plt.xlabel("Trading Days", fontsize=12)
    plt.ylabel("Spot Price ($)", fontsize=12)
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
