from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src import get_project_root
from src.data.loader import OptionMetricsLoader


class DataPipeline:
    """Manages data persistence and retrieval."""

    RAW_DATA_DIR = get_project_root() / "data" / "raw"

    def __init__(self):
        self.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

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
    def _io(path: Path, data: pd.DataFrame | None = None) -> pd.DataFrame | None:
        file_path = path.with_suffix(".parquet")
        if data is not None:
            data.to_parquet(file_path, index=False)
            return None

        if not file_path.exists():
            raise FileNotFoundError(f"{file_path} does not exist")

        return pd.read_parquet(file_path)

    def run(
        self,
        mode: str,
        dataset_configs: list[dict],
        params: dict[str, Any],
    ) -> dict[str, pd.DataFrame]:
        """Executes the loading pipeline based on mode."""
        assert mode in ["last", "new"]

        results = {}

        if mode == "last":
            folder = self._get_latest_run()
            if folder:
                print(f"Loading from existing run: {folder.name}")

                for config in dataset_configs:
                    name = config["name"]
                    results[name] = self._io(folder / name)
                    print(f"Restored {name}: {len(results[name])} rows")

                return results
            else:
                print("No previous run found. Starting a new run.")

        folder = self._create_run()
        print(f"Starting new run: {folder.name}")

        with OptionMetricsLoader() as loader:
            for config in dataset_configs:
                name = config["name"]

                # Determine which method to call
                if name == "taq_1min":
                    df = loader.load_taq(
                        params["ticker"], params["start_date"], params["end_date"]
                    )
                else:
                    df = loader.load_table(config, **params)

                results[name] = df
                self._io(folder / name, data=df)

        self._save_metadata(folder, params, results)

        return results

    @staticmethod
    def _save_metadata(folder: Path, parameters: dict, data: dict):
        with open(folder / "metadata.txt", "w") as f:
            f.write(f"Run Date: {datetime.now()}\nParams: {parameters}\n\nDatasets:\n")
            for k, v in data.items():
                f.write(f"{k}: {len(v)} rows\n")


if __name__ == "__main__":
    # S&P 500 Index (SPX) is not traded.
    # SPDR S&P 500 ETF Trust (SPY) is the tradable asset that tracks the index
    TICKER = "SPY"

    START_DATE = "2010-01-01"
    END_DATE = "2024-12-31"
    MODE = "new"  # options: "new", "last"

    configs = [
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
        },
        {
            "name": "opprcd",
            "sql_file": "optionm_opprcd.sql",
            "yearly_key": "opprcd",
            "date_cols": ["date", "exdate"],
        },
    ]

    params = {"ticker": TICKER, "start_date": START_DATE, "end_date": END_DATE}

    try:
        pipeline = DataPipeline()
        pipeline.run(MODE, configs, params)
        print("Pipeline completed successfully.")
    except Exception as e:
        print(f"Pipeline failed: {e}")
        raise
