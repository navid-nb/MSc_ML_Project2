import pandas as pd

from src.data.pipeline import DataPipeline


class Coverage:
    """
    Manages data quality assurance, alignment, and optimization.
    """

    def run(
        self, data: dict[str, pd.DataFrame], reference_table: str = "secprd"
    ) -> dict[str, pd.DataFrame]:
        """Executes the full coverage analysis and cleaning pipeline."""

        # align all datasets to the reference table's dates
        data = self._align_datasets(data, reference_table)

        # analyze missing values (pre-cleaning)
        self._missing_values_analysis(data)

        # volsurf data cleaning
        if "volsurf" in data:
            data["volsurf"] = self._process_volsurf(data["volsurf"])

        # optimization
        # data = self._optimize_memory(data)

        # final report
        self._data_overview(data)

        return data

    @staticmethod
    def _print_header(title: str) -> None:
        print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")

    def _align_datasets(
        self, data: dict[str, pd.DataFrame], reference_table: str
    ) -> dict[str, pd.DataFrame]:
        """Filters all datasets to match the master schedule and reports status."""
        self._print_header("ALIGNING DATASETS")
        #

        if reference_table not in data:
            print(f"Reference table '{reference_table}' not found. Skipping alignment.")
            return data

        # create the master schedule
        master_dates = pd.to_datetime(data[reference_table]["date"]).unique()
        master_dates = pd.DatetimeIndex(master_dates).sort_values()
        print(f"Master Schedule ({reference_table}): {len(master_dates)} trading days")

        aligned_data = {}

        for name, df in data.items():
            original_count = len(df)

            # case A: Standard Date Column
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                mask = df["date"].isin(master_dates)
                aligned_data[name] = df[mask].copy()

            # case B: TAQ Data (Datetime column)
            elif "datetime" in df.columns:
                mask = df["datetime"].dt.normalize().isin(master_dates)
                aligned_data[name] = df[mask].copy()

            else:
                aligned_data[name] = df.copy()

            # report changes
            new_count = len(aligned_data[name])
            if new_count < original_count:
                diff = original_count - new_count
                if "date" in df.columns and name != reference_table:
                    print(f"  -> {name}: Dropped {diff} rows (Non-matching dates)")
                else:
                    print(f"  -> {name}: Filtered to match schedule.")
            else:
                print(f"  -> {name}: Already aligned.")

        return aligned_data

    def _missing_values_analysis(self, data: dict[str, pd.DataFrame]) -> None:
        """Reports columns with missing values including percentages."""
        self._print_header("MISSING VALUES ANALYSIS")
        has_missing = False
        for name, df in data.items():
            missing = df.isnull().sum()
            if missing.sum() > 0:
                has_missing = True
                print(f"\n{name}:")
                # Filter for columns with missing data
                missing_cols = missing[missing > 0]
                total_rows = len(df)

                for col, count in missing_cols.items():
                    pct = (count / total_rows) * 100
                    print(f"  {col:<20} {count:>8} ({pct:.2f}%)")

        if not has_missing:
            print("No missing values found.")

    def _process_volsurf(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handles missing data in Volatility Surface.
        Strategy: Drop rows. Only impute if an entire day is at risk of being lost.
        """
        self._print_header("PROCESSING VOLSURF")
        #

        initial_dates = df["date"].nunique()
        cols_to_check = ["impl_volatility", "dispersion"]

        # identify rows with missing data
        null_mask = df[cols_to_check].isnull().any(axis=1)
        missing_count = null_mask.sum()

        if missing_count == 0:
            print("No missing values found.")
            return df

        # check if dropping these rows kills any dates
        daily_nulls = df[null_mask].groupby("date").size()
        dates_with_nulls = daily_nulls.index
        daily_counts = df[df["date"].isin(dates_with_nulls)].groupby("date").size()

        dates_at_risk = daily_nulls[daily_nulls == daily_counts].index.tolist()

        if dates_at_risk:
            print(f"Dropping nulls would completely remove {len(dates_at_risk)} dates.")
            print("Action: Dropping partial nulls, keeping full-null days.")
            safe_drop_mask = (null_mask) & (~df["date"].isin(dates_at_risk))
            df_clean = df[~safe_drop_mask].copy()
        else:
            print(
                f"Safe to drop {missing_count} rows. No unique trading dates will be lost."
            )
            df_clean = df.dropna(subset=cols_to_check).copy()

        final_dates = df_clean["date"].nunique()
        print(f"Rows dropped: {len(df) - len(df_clean)}")
        print(f"Dates before: {initial_dates} -> Dates after: {final_dates}")

        return df_clean

    def _optimize_memory(
        self, data: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Downcasts float64 to float32 and int64 to smaller ints."""
        self._print_header("OPTIMIZING MEMORY")
        #

        optimized_data = {}

        for name, df in data.items():
            start_mem = df.memory_usage(deep=True).sum() / 1024**2

            # floats
            for col in df.select_dtypes(include=["float64"]).columns:
                df[col] = df[col].astype("float32")

            # ints
            for col in df.select_dtypes(include=["int64"]).columns:
                df[col] = pd.to_numeric(df[col], downcast="integer")

            end_mem = df.memory_usage(deep=True).sum() / 1024**2
            reduction = (start_mem - end_mem) / start_mem * 100

            print(
                f"{name:<10}: {start_mem:>6.2f} MB -> {end_mem:>6.2f} MB ({reduction:.1f}% reduction)"
            )
            optimized_data[name] = df

        return optimized_data

    def _data_overview(self, data: dict[str, pd.DataFrame]) -> None:
        self._print_header("DATASET OVERVIEW")
        stats = []
        for name, df in data.items():
            # determine unique dates based on column availability
            if "date" in df.columns:
                u_dates = df["date"].nunique()
            elif "datetime" in df.columns:
                u_dates = df["datetime"].dt.normalize().nunique()
            else:
                u_dates = "N/A"

            stats.append(
                {
                    "Dataset": name,
                    "Rows": len(df),
                    "Cols": len(df.columns),
                    "MB": round(df.memory_usage(deep=True).sum() / (1024**2), 2),
                    "Unique Dates": u_dates,
                }
            )
        print(pd.DataFrame(stats))

        self._print_header("COLUMN DETAILS")
        for name, df in data.items():
            print(f"\n{name.upper()}:")
            print(df.dtypes)


if __name__ == "__main__":
    raw_data = DataPipeline().run(
        ticker="SPY",
        start_date="2010-01-01",
        end_date="2024-12-31",
        mode="last",
    )

    _ = Coverage().run(raw_data)
