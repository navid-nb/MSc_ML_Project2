from datetime import datetime
from pathlib import Path

import pandas as pd

from src import get_project_root
from src.data.loader import OptionMetricsLoader

DEFAULT_DATASET_CONFIGS = [
    {"name": "vix", "sql_file": "cboe_cboe.sql", "date_cols": ["date"]},
    {
        "name": "volsurf",
        "sql_file": "optionm_vsurf.sql",
        "yearly_key": "volsurf",
        "date_cols": ["date"],
    },
    {"name": "secprd", "sql_file": "optionm_secprd.sql", "date_cols": ["date"]},
    {"name": "opvold", "sql_file": "optionm_opvold.sql", "date_cols": ["date"]},
    {"name": "zerocd", "sql_file": "optionm_zerocd.sql", "date_cols": ["date"]},
    {
        "name": "fwdprd",
        "sql_file": "optionm_fwdprd.sql",
        "yearly_key": "fwdprd",
        "date_cols": ["date", "expiration"],
    },
    {
        "name": "taq_1min",
        "sql_file": "taq_1min_spy.sql",
        "date_cols": ["datetime"],
    },
    {
        "name": "opprcd",
        "sql_file": "optionm_opprcd.sql",
        "yearly_key": "opprcd",
        "date_cols": ["date", "exdate"],
    },
]


class DataPipeline:
    """Manages data persistence and retrieval."""

    RAW_DATA_DIR = get_project_root() / "data" / "raw"
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    def _get_latest_run(self) -> Path | None:
        runs = [
            d
            for d in self.RAW_DATA_DIR.iterdir()
            if d.is_dir() and d.name.startswith("run_")
        ]
        return sorted(runs, key=lambda x: x.name)[-1] if runs else None

    def _create_run(self) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.RAW_DATA_DIR / f"run_{ts}"
        path.mkdir(exist_ok=True)
        return path

    @staticmethod
    def _read_dataset(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        return pd.read_parquet(path)

    def run(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        mode: str,
        dataset_configs: list[dict] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Executes the loading pipeline based on mode."""
        assert mode in ["last", "new"]

        if dataset_configs is None:
            dataset_configs = DEFAULT_DATASET_CONFIGS

        parameters = {"ticker": ticker, "start_date": start_date, "end_date": end_date}
        results = {}

        # Parse filter dates
        filter_start = pd.to_datetime(start_date)
        filter_end = pd.to_datetime(end_date)

        if mode == "last":
            folder = self._get_latest_run()
            if folder:
                print(f"Loading from existing run: {folder.name}")
                print(f"Applying date filters: {start_date} to {end_date}")

                for config in dataset_configs:
                    name = config["name"]
                    df = self._read_dataset(folder / name)

                    # Use the first column in 'date_cols' as the primary filter key
                    date_keys = config.get("date_cols", [])
                    if date_keys and not df.empty:
                        primary_date_col = date_keys[0]

                        if primary_date_col in df.columns:
                            # Ensure column is datetime for comparison
                            if not pd.api.types.is_datetime64_any_dtype(
                                df[primary_date_col]
                            ):
                                df[primary_date_col] = pd.to_datetime(
                                    df[primary_date_col]
                                )

                            # Apply Filter
                            mask = (df[primary_date_col] >= filter_start) & (
                                df[primary_date_col] <= filter_end
                            )
                            df = df[mask].copy()

                    results[name] = df
                    print(f"Restored {name}: {len(results[name])} rows")
                return results
            else:
                print("No previous run found. Starting a new run.")

        folder = self._create_run()
        print(f"Starting new run: {folder.name}")

        with OptionMetricsLoader() as loader:
            for config in dataset_configs:
                name = config["name"]
                dataset_dir = folder / name
                dataset_dir.mkdir(parents=True, exist_ok=True)

                data_chunks = []

                # Determine generator source
                if name == "taq_1min":
                    generator = loader.load_taq(
                        parameters["ticker"],
                        parameters["start_date"],
                        parameters["end_date"],
                    )
                else:
                    generator = loader.load_table(config, **parameters)

                # Iterate generator and save chunks
                for suffix, df in generator:
                    file_name = (
                        f"{name}_{suffix}.parquet"
                        if suffix != "all"
                        else f"{name}.parquet"
                    )
                    file_path = dataset_dir / file_name
                    df.to_parquet(file_path, index=False)
                    data_chunks.append(df)

                if data_chunks:
                    results[name] = pd.concat(data_chunks, ignore_index=True)
                else:
                    results[name] = pd.DataFrame()

        return results


if __name__ == "__main__":
    _ = DataPipeline().run(
        ticker="SPY",
        start_date="2010-01-01",
        end_date="2024-12-31",
        mode="last",  # options: "new", "last"
    )

    print("Pipeline completed successfully.")
