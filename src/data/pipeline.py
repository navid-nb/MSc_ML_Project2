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
    def _read_dataset(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        # Reads directory of parquet files automatically
        return pd.read_parquet(path)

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
                    results[name] = self._read_dataset(folder / name)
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
                        params["ticker"], params["start_date"], params["end_date"]
                    )
                else:
                    generator = loader.load_table(config, **params)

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

        self._save_metadata(folder, params, results)
        return results

    @staticmethod
    def _save_metadata(folder: Path, parameters: dict, data: dict):
        with open(folder / "metadata.txt", "w") as f:
            f.write(f"Run Date: {datetime.now()}\nParams: {parameters}\n\nDatasets:\n")
            for k, v in data.items():
                f.write(f"{k}: {len(v)} rows\n")


if __name__ == "__main__":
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
