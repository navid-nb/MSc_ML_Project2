import pandas as pd

from src.data.pipeline import DataPipeline


def print_header(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def data_overview(data: dict[str, pd.DataFrame]) -> None:
    """Prints basic stats and memory usage per dataset."""
    print_header("DATASET OVERVIEW")
    stats = []
    for name, df in data.items():
        stats.append(
            {
                "Dataset": name,
                "Rows": len(df),
                "Cols": len(df.columns),
                "MB": round(df.memory_usage(deep=True).sum() / (1024**2), 2),
            }
        )
    print(pd.DataFrame(stats))

    print_header("COLUMN DETAILS")
    for name, df in data.items():
        print(f"{name}: {', '.join(df.columns)}")


def missing_values_analysis(data: dict[str, pd.DataFrame]) -> None:
    """Reports columns with missing values."""
    print_header("MISSING VALUES")
    has_missing = False
    for name, df in data.items():
        missing = df.isnull().sum()
        if missing.sum() > 0:
            has_missing = True
            print(f"\n{name}:")
            print(missing[missing > 0])

    if not has_missing:
        print("No missing values found.")


def date_range_coverage(data: dict[str, pd.DataFrame]) -> None:
    """Summarizes date ranges for datasets containing a 'date' column."""
    print_header("DATE COVERAGE")
    coverage = []
    for name, df in data.items():
        if "date" in df.columns:
            coverage.append(
                {
                    "Dataset": name,
                    "Start": df["date"].min(),
                    "End": df["date"].max(),
                    "Unique": df["date"].nunique(),
                }
            )
    print(pd.DataFrame(coverage))


if __name__ == "__main__":
    data = DataPipeline().run(
        ticker="SPY",
        start_date="2010-01-01",
        end_date="2024-12-31",
        mode="last",
    )
    data_overview(data)
    missing_values_analysis(data)
    date_range_coverage(data)
