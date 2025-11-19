import pandas as pd


def data_overview(data: pd.DataFrame) -> None:
    """
    Displays an overview of the datasets including number of rows, columns, and memory usage.

    Parameters:
    data (dict): A dictionary where keys are dataset names and values are pandas DataFrames.
    """
    print("=" * 70)
    print("📊 DATASET OVERVIEW")
    print("=" * 70)

    overview_data = []
    for name, df in data.items():
        memory_mb = df.memory_usage(deep=True).sum() / (1024**2)
        overview_data.append(
            {
                "Dataset": name,
                "Rows": f"{len(df):,}",
                "Columns": len(df.columns),
                "Memory (MB)": f"{memory_mb:.2f}",
            }
        )

    overview_df = pd.DataFrame(overview_data)
    display(overview_df)

    # Column details
    print("\n" + "=" * 70)
    print("📋 COLUMN DETAILS")
    print("=" * 70)
    for name, df in data.items():
        print(f"\n{name.upper()}:")
        print(f"  {', '.join(df.columns.tolist())}")


def missing_values_analysis(data: pd.DataFrame) -> None:
    """
    Analyzes and reports missing values in the datasets.

    Parameters:
    data (dict): A dictionary where keys are dataset names and values are pandas DataFrames.
    """
    print("=" * 70)
    print("🔍 MISSING VALUES ANALYSIS")
    print("=" * 70)

    missing_summary = []

    for name, df in data.items():
        missing = df.isnull().sum()
        total_cells = len(df) * len(df.columns)
        total_missing = missing.sum()

        if total_missing > 0:
            print(f"\n⚠️  {name.upper()}:")
            missing_pct = (missing / len(df) * 100).round(2)
            for col in missing[missing > 0].index:
                count = missing[col]
                pct = missing_pct[col]
                print(f"  {col:30s}: {count:>8,} rows ({pct:>6.2f}%)")
                missing_summary.append(
                    {"Dataset": name, "Column": col, "Missing": count, "Percent": pct}
                )
        else:
            print(f"✓ {name:12s}: No missing values")

    if missing_summary:
        print("\n" + "=" * 70)
        print("📊 MISSING VALUES SUMMARY")
        print("=" * 70)
        missing_df = pd.DataFrame(missing_summary)
        display(missing_df)
    else:
        print("\n✅ No missing values in any dataset!")


def date_range_coverage(data: pd.DataFrame, secprd: pd.DataFrame) -> None:
    """
    Analyzes and reports the date range coverage of datasets with a 'date' column.

    Parameters:
    data (dict): A dictionary where keys are dataset names and values are pandas DataFrames.
    secprd (pd.DataFrame): The secprd DataFrame used as a reference for date gaps.
    """
    print("=" * 70)
    print("📅 DATE RANGE COVERAGE")
    print("=" * 70)

    date_coverage = []

    for name, df in data.items():
        if "date" in df.columns:
            min_date = df["date"].min()
            max_date = df["date"].max()
            unique_dates = df["date"].nunique()

            print(f"\n{name.upper()}:")
            print(f"  Start:        {min_date}")
            print(f"  End:          {max_date}")
            print(f"  Unique dates: {unique_dates:,}")

            date_coverage.append(
                {
                    "Dataset": name,
                    "Start": min_date,
                    "End": max_date,
                    "Unique Dates": unique_dates,
                }
            )

    print("\n" + "=" * 70)
    date_df = pd.DataFrame(date_coverage)
    display(date_df)

    # Check for date gaps (using secprd as reference - should be continuous)
    print("\n🔍 Checking for date gaps (using secprd)...")
    secprd_dates = pd.to_datetime(secprd["date"]).sort_values()
    date_range = pd.date_range(
        start=secprd_dates.min(), end=secprd_dates.max(), freq="D"
    )
    missing_dates = date_range.difference(secprd_dates)
    if len(missing_dates) > 0:
        print(f"⚠️  Found {len(missing_dates)} missing dates (likely weekends/holidays)")
    else:
        print("✓ No unexpected date gaps")
