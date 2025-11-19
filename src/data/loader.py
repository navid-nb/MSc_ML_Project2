from typing import Any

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

    def _execute(self, query: str, name: str, date_cols: list[str]) -> pd.DataFrame:
        self._print_expected_rows(query, name)
        return pd.read_sql(sql=text(query), con=self.db.engine, parse_dates=date_cols)

    def _print_expected_rows(self, query: str, name: str) -> None:
        print(f"Calculating expected row count for {name}...")
        count_query = f"SELECT COUNT(*) FROM ({query}) AS count_wrapper"
        count_df = pd.read_sql(sql=text(count_query), con=self.db.engine)
        count = count_df.iloc[0, 0]
        print(f"..Expecting {count:,} rows for {name}")

    def _build_union_query(
        self, template: str, table_key: str, start: str, end: str, **params
    ) -> str:
        base = self.YEARLY_TABLES[table_key]
        s_year, e_year = pd.to_datetime(start).year, pd.to_datetime(end).year
        years = [y for y in range(1996, 2024) if s_year <= y <= e_year]

        if not years:
            raise ValueError(f"No data available for range {start} to {end}")

        queries = [
            f"({template.format(table_name=f'optionm.{base}{y}', **params)})"
            for y in years
        ]
        return f"SELECT * FROM ({' UNION ALL '.join(queries)}) AS combined"

    def load_table(self, config: dict[str, Any], **params) -> pd.DataFrame:
        """Generic loader for standard SQL queries."""
        sql = self._load_template(config["sql_file"])
        date_cols = config.get("date_cols")
        name = config["name"]

        print(f"Preparing query for {name}...")

        if "yearly_key" in config:
            query = self._build_union_query(
                sql,
                config["yearly_key"],
                params["start_date"],
                params["end_date"],
                **params,
            )
        else:
            query = sql.format(**params)

        print(f"Executing load for {name}...")
        df = self._execute(query=query, name=name, date_cols=date_cols)
        print(f"Loaded {len(df)} rows for {name}")
        return df

    def load_taq(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Specialized loader for TAQ millisecond data."""
        print(f"Loading TAQ 1-min candles for {ticker}...")
        nyse = mcal.get_calendar("NYSE")
        days = nyse.valid_days(start_date=start_date, end_date=end_date)
        template = self._load_template("taq_1min_spy.sql")

        queries = []
        for d in days:
            t_name = f"taqmsec.ctm_{d.strftime('%Y%m%d')}"
            queries.append(
                template.format(
                    table_name=t_name, date=d.strftime("%Y-%m-%d"), ticker=ticker
                )
            )

        if not queries:
            return pd.DataFrame()

        final_query = f"""
            WITH all_trades AS ({' UNION ALL '.join(queries)})
            SELECT date, minute_of_day, MIN(time_m) as first, (ARRAY_AGG(price ORDER BY time_m))[1] as open,
                   MAX(price) as high, MIN(price) as low, (ARRAY_AGG(price ORDER BY time_m DESC))[1] as close,
                   SUM(size) as volume, COUNT(*) as trades
            FROM all_trades GROUP BY date, minute_of_day ORDER BY date, minute_of_day
        """

        df = self._execute(query=final_query, name=f"TAQ_{ticker}", date_cols=["date"])
        df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(
            df["minute_of_day"], unit="m"
        )
        return df[["datetime", "open", "high", "low", "close", "volume", "trades"]]
