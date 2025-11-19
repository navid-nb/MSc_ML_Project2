from typing import Any, Generator

import pandas as pd
import pandas_market_calendars as mcal
import wrds
from sqlalchemy import text

from src import get_project_root


class OptionMetricsLoader:
    """Handles database connections and query execution for WRDS."""

    YEARLY_TABLES = {
        "volsurf": "vsurfd",
        "opprcd": "opprcd",
        "fwdprd": "fwdprd",
    }
    MIGRATIONS_DIR = get_project_root() / "src" / "data" / "migrations"

    def __init__(self) -> None:
        self.db: wrds.Connection | None = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def connect(self) -> None:
        if self.db is None:
            print("Connecting to WRDS...")
            self.db = wrds.Connection()

    def close(self) -> None:
        if self.db:
            self.db.close()
            self.db = None

    def _load_template(self, filename: str) -> str:
        path = self.MIGRATIONS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"SQL file not found: {path}")
        with open(path, "r") as f:
            return f.read()

    def _execute(
        self, query: str, name: str, date_cols: list[str] | None = None
    ) -> pd.DataFrame:
        self._print_expected_rows(query, name)
        return pd.read_sql(sql=text(query), con=self.db.engine, parse_dates=date_cols)

    def _print_expected_rows(self, query: str, name: str) -> None:
        if not self.db:
            return
        print(f"Calculating expected row count for {name}...")
        # Wraps the query to count rows. For TAQ unions, this triggers
        # the aggregation scan for the whole year but avoids transferring data.
        count_query = f"SELECT COUNT(*) FROM ({query}) AS count_wrapper"
        try:
            count_df = pd.read_sql(sql=text(count_query), con=self.db.engine)
            count = count_df.iloc[0, 0]
            print(f"..Expecting {count:,} rows for {name}")
        except Exception as e:
            print(f"Warning: Could not pre-calculate row count. {e}")

    def load_table(
        self, config: dict[str, Any], **params
    ) -> Generator[tuple[str, pd.DataFrame], None, None]:
        """Yields (suffix, DataFrame) tuples. Splits yearly tables by year."""
        sql_template = self._load_template(config["sql_file"])
        date_cols = config.get("date_cols")
        name = config["name"]

        if "yearly_key" in config:
            base_table = self.YEARLY_TABLES[config["yearly_key"]]
            s_year = pd.to_datetime(params["start_date"]).year
            e_year = pd.to_datetime(params["end_date"]).year
            years = [y for y in range(1996, 2025) if s_year <= y <= e_year]

            if not years:
                raise ValueError(f"No data available for range {s_year}-{e_year}")

            print(f"Loading {name} in {len(years)} yearly chunks...")

            for year in years:
                table_name = f"optionm.{base_table}{year}"
                query = sql_template.format(table_name=table_name, **params)
                chunk_name = f"{name}_{year}"

                df = self._execute(query, chunk_name, date_cols)
                yield str(year), df

        else:
            print(f"Loading {name} (single query)...")
            query = sql_template.format(**params)
            df = self._execute(query, name, date_cols)
            yield "all", df

    def load_taq(
        self, ticker: str, start_date: str, end_date: str
    ) -> Generator[tuple[str, pd.DataFrame], None, None]:
        """Loads TAQ data, aggregates to 1-min candles, yields by Year."""
        print(f"Loading TAQ 1-min candles for {ticker}...")
        nyse = mcal.get_calendar("NYSE")
        all_days = nyse.valid_days(start_date=start_date, end_date=end_date)
        days_by_year = pd.Series(all_days).groupby(all_days.year)  # noqa
        template = self._load_template("taq_1min_spy.sql")

        for year, days_in_year in days_by_year:
            print(f"Preparing TAQ query for {year} ({len(days_in_year)} days)...")

            daily_queries = []
            for d in days_in_year:
                t_name = f"taqmsec.ctm_{d.strftime('%Y%m%d')}"
                daily_queries.append(
                    template.format(
                        table_name=t_name, date=d.strftime("%Y-%m-%d"), ticker=ticker
                    )
                )

            if not daily_queries:
                print(f"No valid queries generated for {year}")
                continue

            full_query = " UNION ALL ".join(daily_queries)
            full_query = f"SELECT * FROM ({full_query}) AS yearly_data ORDER BY date ASC, minute_of_day ASC"

            df = self._execute(full_query, name=f"TAQ_{ticker}_{year}")
            df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(
                df["minute_of_day"], unit="m"
            )
            cols = [
                "datetime",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "trades",
            ]
            yield str(year), df[cols]
