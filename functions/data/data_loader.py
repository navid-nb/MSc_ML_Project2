"""
OptionMetrics Data Loader with Smart Yearly Table Handling

This module provides functions to load data from OptionMetrics via WRDS,
with automatic handling of tables that are split by year (vsurfd, opprcd).

Functions:
----------
- load_volsurf(ticker, start_date, end_date) → DataFrame
- load_opprcd(ticker, start_date, end_date) → DataFrame
- load_secprd(ticker, start_date, end_date) → DataFrame
- load_opvold(ticker, start_date, end_date) → DataFrame
- load_zerocd(start_date, end_date) → DataFrame
- load_forward_price(ticker, start_date, end_date) → DataFrame
- load_vix(start_date, end_date) → DataFrame

Usage:
------
```python
from functions.data.data_loader import load_volsurf, load_opprcd

# Load data - Python handles yearly table logic automatically
volsurf_df = load_volsurf('SPX', '2010-01-01', '2024-12-31')
opprcd_df = load_opprcd('SPX', '2010-01-01', '2024-12-31')
```
"""

from pathlib import Path
import pandas as pd
import wrds
from typing import Optional, List
from sqlalchemy import text


class OptionMetricsLoader:
    """
    Data loader for OptionMetrics with smart yearly table handling.
    
    Attributes:
    -----------
    migrations_dir : Path
        Directory containing SQL migration files
    YEARLY_TABLES : dict
        Mapping of table keys to base table names for yearly tables
    """
    
    # Mapping for tables that are split by year
    YEARLY_TABLES = {
        'volsurf': 'vsurfd',    # volsurf -> vsurfd1996, vsurfd1997, ...
        'opprcd': 'opprcd',     # opprcd -> opprcd1996, opprcd1997, ...
        'fwdprd': 'fwdprd',     # fwdprd -> fwdprd1996, fwdprd1997, ...
    }
    
    def __init__(self):
        """Initialize the loader with paths and connection."""
        self.migrations_dir = Path(__file__).parent.parent.parent / 'data' / 'migrations'
        self.db = None
        
    @property
    def wrds_connection(self):
        """Get the WRDS connection object."""
        if self.db is None:
            raise RuntimeError("WRDS connection not established. Call connect() first.")
        return self.db
        
    def connect(self):
        """Establish connection to WRDS database."""
        if self.db is None:
            print("🔗 Connecting to WRDS...")
            self.db = wrds.Connection()
            print("✓ Connected to WRDS")
        return self.db
    
    def close(self):
        """Close WRDS database connection."""
        if self.db is not None:
            try:
                self.db.close()
            except Exception as e:
                print(f"⚠️ Warning: Error closing connection: {e}")
            finally:
                self.db = None
                print("✓ WRDS connection closed")
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
    
    def _load_sql_template(self, sql_file: str) -> str:
        """Load SQL template from migration file."""
        sql_path = self.migrations_dir / sql_file
        if not sql_path.exists():
            raise FileNotFoundError(f"SQL file not found: {sql_path}")
        
        with open(sql_path, 'r') as f:
            return f.read()
    
    def _build_yearly_union_query(
        self, 
        sql_template: str, 
        table_key: str, 
        start_date: str, 
        end_date: str, 
        **params
    ) -> str:
        """
        Build UNION ALL query for tables split by year.
        
        Parameters:
        -----------
        sql_template : str
            SQL query template with {table_name} placeholder
        table_key : str
            Key in YEARLY_TABLES dict ('volsurf', 'opprcd')
        start_date : str
            Start date (YYYY-MM-DD)
        end_date : str
            End date (YYYY-MM-DD)
        **params : dict
            Additional parameters for SQL template (e.g., ticker)
        
        Returns:
        --------
        str : Complete SQL query with UNION ALL for relevant years
        """
        # Get base table name
        base_table = self.YEARLY_TABLES[table_key]
        
        # Determine year range
        start_year = pd.to_datetime(start_date).year
        end_year = pd.to_datetime(end_date).year
        
        # Available years (update this when new years are added to WRDS)
        # As of 2024-07-15, OptionMetrics has data through 2023
        available_years = range(1996, 2024)  # 1996-2023
        
        # Filter to only years in our date range
        query_years = [y for y in available_years if start_year <= y <= end_year]
        
        if not query_years:
            raise ValueError(f"No available data for date range {start_date} to {end_date}")
        
        print(f"📅 Querying {len(query_years)} yearly tables: {base_table}{query_years[0]}-{base_table}{query_years[-1]}")
        
        # Generate individual queries for each year
        yearly_queries = []
        for year in query_years:
            table_name = f"optionm.{base_table}{year}"
            
            # Replace {table_name} and other params in template
            year_query = sql_template.format(
                table_name=table_name,
                start_date=start_date,
                end_date=end_date,
                **params
            )
            yearly_queries.append(f"({year_query})")
        
        # Combine with UNION ALL
        union_query = "\nUNION ALL\n".join(yearly_queries)
        
        # Wrap in subquery
        final_query = f"""
SELECT * FROM (
{union_query}
) AS combined_{base_table}
"""
        
        return final_query
    
    def _execute_query(
        self, 
        query: str, 
        date_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Execute SQL query and return DataFrame.
        
        Parameters:
        -----------
        query : str
            SQL query to execute
        date_cols : list of str, optional
            Column names to parse as dates
        
        Returns:
        --------
        DataFrame : Query results
        """
        # Ensure connection is established
        if self.db is None:
            self.connect()
        
        # Verify connection is still alive
        if self.db is None:
            raise RuntimeError("Failed to establish WRDS connection")
        
        # Use pandas.read_sql with SQL Alchemy engine for better compatibility
        try:
            # Get the SQL Alchemy engine from WRDS connection
            engine = self.db.engine
            
            # Execute query using pandas with the engine
            df = pd.read_sql(
                sql=text(query),
                con=engine,
                parse_dates=date_cols if date_cols else None
            )
            
            if df is None or df.empty:
                print("⚠️ Warning: Query returned no data")
                return pd.DataFrame()
            
            return df
            
        except Exception as e:
            print(f"❌ Error executing query: {e}")
            print(f"   Query preview: {query[:200]}...")
            raise
    
    # ========================================
    # YEARLY TABLE LOADERS (volsurf, opprcd)
    # ========================================
    
    def load_volsurf(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load volatility surface data from yearly vsurfd tables.
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol (e.g., 'SPX')
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Volatility surface data with columns:
            - date, ticker, days, delta, cp_flag
            - impl_volatility, impl_strike, impl_premium, dispersion
            - cusip, sic, index_flag, exchange_d, class, issue_type, industry_group
        
        Example:
        --------
        >>> loader = OptionMetricsLoader()
        >>> volsurf = loader.load_volsurf('SPX', '2010-01-01', '2024-12-31')
        >>> print(f"Loaded {len(volsurf):,} rows")
        """
        print(f"\n🔄 Loading volsurf data for {ticker} ({start_date} to {end_date})...")
        
        # Load SQL template
        sql_template = self._load_sql_template('optionm_vsurf.sql')
        
        # Build UNION ALL query for relevant years
        query = self._build_yearly_union_query(
            sql_template=sql_template,
            table_key='volsurf',
            start_date=start_date,
            end_date=end_date,
            ticker=ticker
        )
        
        # Execute query
        df = self._execute_query(query, date_cols=['date'])
        
        print(f"✓ Loaded {len(df):,} rows from volsurf")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  Unique days to expiration: {df['days'].nunique()}")
        
        return df
    
    def load_opprcd(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load option prices from yearly opprcd tables.
        
        ⚠️  WARNING: This is a VERY LARGE table. Expect long load times!
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol (e.g., 'SPX')
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Option prices with columns:
            - date, ticker, exdate, cp_flag, strike_price
            - best_bid, best_offer, volume, open_interest
            - impl_volatility, delta, gamma, vega, theta
            - symbol, optionid, forward_price, exercise_style
            - (and many more contract specifications)
        
        Example:
        --------
        >>> loader = OptionMetricsLoader()
        >>> opprcd = loader.load_opprcd('SPX', '2010-01-01', '2024-12-31')
        >>> print(f"Loaded {len(opprcd):,} contracts")
        """
        print(f"\n🔄 Loading opprcd data for {ticker} ({start_date} to {end_date})...")
        print(f"⚠️  This is a LARGE table, may take several minutes...")
        
        # Load SQL template
        sql_template = self._load_sql_template('optionm_opprcd.sql')
        
        # Build UNION ALL query for relevant years
        query = self._build_yearly_union_query(
            sql_template=sql_template,
            table_key='opprcd',
            start_date=start_date,
            end_date=end_date,
            ticker=ticker
        )
        
        # Execute query
        df = self._execute_query(query, date_cols=['date', 'exdate'])
        
        print(f"✓ Loaded {len(df):,} rows from opprcd")
        print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  Unique strikes: {df['strike_price'].nunique():,}")
        print(f"  Call/Put split: {df['cp_flag'].value_counts().to_dict()}")
        
        return df
    
    # ========================================
    # REGULAR TABLE LOADERS (single tables)
    # ========================================
    
    def load_secprd(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load security prices (daily SPX prices).
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol (e.g., 'SPX')
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Daily prices with columns:
            - date, ticker, open, high, low, close, volume
            - return, cfadj, shrout, cfret
        """
        print(f"\n🔄 Loading secprd (prices) for {ticker} ({start_date} to {end_date})...")
        
        sql_template = self._load_sql_template('optionm_secprd.sql')
        query = sql_template.format(
            start_date=start_date,
            end_date=end_date,
            ticker=ticker
        )
        
        df = self._execute_query(query, date_cols=['date'])
        
        print(f"✓ Loaded {len(df):,} rows from secprd")
        
        return df
    
    def load_opvold(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load option volume data (aggregated call/put volumes).
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol (e.g., 'SPX')
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Option volume data with columns:
            - date, ticker, cp_flag
            - volume, open_interest
        """
        print(f"\n🔄 Loading opvold (option volume) for {ticker} ({start_date} to {end_date})...")
        
        sql_template = self._load_sql_template('optionm_opvold.sql')
        query = sql_template.format(
            start_date=start_date,
            end_date=end_date,
            ticker=ticker
        )
        
        df = self._execute_query(query, date_cols=['date'])
        
        print(f"✓ Loaded {len(df):,} rows from opvold")
        
        return df
    
    def load_zerocd(
        self, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load zero coupon yield curve (risk-free rates).
        
        Parameters:
        -----------
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Zero coupon rates with columns:
            - date, days (maturity), rate
        
        Note:
        -----
        Use this for risk-free rates instead of FRED. Provides rates
        at multiple maturities (30, 60, 90 days) needed for option pricing.
        """
        print(f"\n🔄 Loading zerocd (risk-free rates) ({start_date} to {end_date})...")
        
        sql_template = self._load_sql_template('optionm_zerocd.sql')
        query = sql_template.format(
            start_date=start_date,
            end_date=end_date
        )
        
        df = self._execute_query(query, date_cols=['date'])
        
        print(f"✓ Loaded {len(df):,} rows from zerocd")
        print(f"  Available maturities: {sorted(df['days'].unique())} days")
        
        return df
    
    def load_forward_price(
        self, 
        ticker: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load forward prices from yearly fwdprd tables (for validation and put-call parity checks).
        
        Parameters:
        -----------
        ticker : str
            Ticker symbol (e.g., 'SPX')
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : Forward prices with columns:
            - secid, date, expiration, amsettlement, forwardprice
        
        Note:
        -----
        This table is split by year (fwdprd1996, fwdprd1997, ..., fwdprd2023).
        The data loader automatically queries only relevant years.
        """
        print(f"\n🔄 Loading forward prices for {ticker} ({start_date} to {end_date})...")
        
        sql_template = self._load_sql_template('optionm_fwdprd.sql')
        
        # Use yearly table query builder
        query = self._build_yearly_union_query(
            sql_template=sql_template,
            table_key='fwdprd',
            start_date=start_date,
            end_date=end_date,
            ticker=ticker
        )
        
        df = self._execute_query(query, date_cols=['date', 'expiration'])
        
        print(f"✓ Loaded {len(df):,} rows from forward prices")
        
        return df
    
    def load_vix(
        self, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Load VIX index data from CBOE (Feature F18).
        
        Parameters:
        -----------
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : VIX data with columns:
            - date, vix (close), open, high, low
        
        Note:
        -----
        This is Feature F18 (vix_level) in your feature set.
        """
        print(f"\n🔄 Loading VIX data ({start_date} to {end_date})...")
        
        try:
            sql_template = self._load_sql_template('cboe_cboe.sql')
            query = sql_template.format(
                start_date=start_date,
                end_date=end_date
            )
            
            df = self._execute_query(query, date_cols=['date'])
            
            print(f"✓ Loaded {len(df):,} rows from VIX")
            if len(df) > 0:
                print(f"  VIX range: {df['vix'].min():.2f} to {df['vix'].max():.2f}")
            
            return df
            
        except Exception as e:
            print(f"❌ Failed to load VIX data")
            print(f"   Error: {type(e).__name__}: {e}")
            raise

    def load_taq_1min(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Load 1-minute candles from TAQ millisecond data.
        
        Parameters:
        -----------
        ticker : str
            ETF ticker (e.g., 'SPY' for S&P 500)
        start_date : str
            Start date in YYYY-MM-DD format
        end_date : str
            End date in YYYY-MM-DD format
        
        Returns:
        --------
        DataFrame : 1-minute OHLCV candles with columns:
            - datetime, open, high, low, close, volume, num_trades
        
        Note:
        -----
        TAQ tables are daily (ctm_YYYYMMDD). This method uses UNION ALL
        to query multiple days in a single query for performance.
        Only trading days have tables (no weekends/holidays).
        """
        import pandas_market_calendars as mcal
        
        print(f"\n🔄 Loading TAQ 1-min candles for {ticker} ({start_date} to {end_date})...")
        
        # Get NYSE trading calendar (excludes holidays)
        nyse = mcal.get_calendar('NYSE')
        trading_days = nyse.valid_days(start_date=start_date, end_date=end_date)
        
        print(f"📅 Querying {len(trading_days)} trading days from TAQ...")
        
        # Load SQL template
        sql_template = self._load_sql_template('taq_1min_spy.sql')
        
        # Build individual SELECT statements for each day
        select_queries = []
        
        for date in trading_days:
            table_date = date.strftime('%Y%m%d')
            table_name = f"taqmsec.ctm_{table_date}"
            
            # Format query for this day
            day_query = sql_template.format(
                table_name=table_name,
                date=date.strftime('%Y-%m-%d'),
                ticker=ticker
            )
            
            select_queries.append(day_query)
        
        # Combine all queries with UNION ALL
        union_query = "\nUNION ALL\n".join(select_queries)
        
        # Wrap in aggregation query
        final_query = f"""
        WITH all_trades AS (
            {union_query}
        )
        SELECT 
            date,
            minute_of_day,
            MIN(time_m) as first_time,
            (ARRAY_AGG(price ORDER BY time_m))[1] AS open,
            MAX(price) AS high,
            MIN(price) AS low,
            (ARRAY_AGG(price ORDER BY time_m DESC))[1] AS close,
            SUM(size) AS volume,
            COUNT(*) AS num_trades
        FROM all_trades
        GROUP BY date, minute_of_day
        ORDER BY date, minute_of_day
        """
        
        # Execute query
        df = self._execute_query(final_query, date_cols=['date'])
        
        # Create datetime column
        df['datetime'] = pd.to_datetime(df['date']) + pd.to_timedelta(df['minute_of_day'], unit='m')
        
        # Select final columns
        df = df[['datetime', 'open', 'high', 'low', 'close', 'volume', 'num_trades']]
        
        print(f"✓ Loaded {len(df):,} 1-minute candles from TAQ")
        print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        print(f"  Avg candles/day: {len(df) / len(trading_days):.1f}")
        
        return df

# ========================================
# Convenience Functions
# ========================================

def load_volsurf(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load volatility surface data (convenience function).
    
    Example:
    --------
    >>> volsurf = load_volsurf('SPX', '2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_volsurf(ticker, start_date, end_date)


def load_opprcd(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load option prices (convenience function).
    
    ⚠️  WARNING: Very large table!
    
    Example:
    --------
    >>> opprcd = load_opprcd('SPX', '2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_opprcd(ticker, start_date, end_date)


def load_secprd(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load security prices (convenience function).
    
    Example:
    --------
    >>> secprd = load_secprd('SPX', '2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_secprd(ticker, start_date, end_date)


def load_opvold(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load option volume (convenience function).
    
    Example:
    --------
    >>> opvold = load_opvold('SPX', '2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_opvold(ticker, start_date, end_date)


def load_zerocd(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load zero coupon rates (convenience function).
    
    Example:
    --------
    >>> zerocd = load_zerocd('2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_zerocd(start_date, end_date)


def load_forward_price(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load forward prices (convenience function).
    
    Example:
    --------
    >>> fwd = load_forward_price('SPX', '2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_forward_price(ticker, start_date, end_date)


def load_vix(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load VIX data (convenience function).
    
    Example:
    --------
    >>> vix = load_vix('2010-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_vix(start_date, end_date)

def load_taq_1min(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load TAQ 1-minute candles (convenience function).
    
    Example:
    --------
    >>> taq = load_taq_1min('SPY', '2024-01-01', '2024-12-31')
    """
    with OptionMetricsLoader() as loader:
        return loader.load_taq_1min(ticker, start_date, end_date)

# ========================================
# Batch Loader for All Essential Data
# ========================================

def load_all_essential_data(
    ticker: str = 'SPX',
    start_date: str = '2010-01-01',
    end_date: str = '2024-12-31'
) -> dict:
    """
    Load all 7 essential datasets for the project in one go.
    
    Parameters:
    -----------
    ticker : str
        Ticker symbol (default: 'SPX')
    start_date : str
        Start date (default: '2010-01-01')
    end_date : str
        End date (default: '2024-12-31')
    
    Returns:
    --------
    dict : Dictionary with all datasets:
        - 'volsurf': Volatility surface (for F1-F5)
        - 'secprd': Security prices (for F7, F19-F20)
        - 'opvold': Option volume (for F13-F14, F16)
        - 'opprcd': Option prices (for F15)
        - 'zerocd': Risk-free rates
        - 'fwdprd': Forward prices (validation)
        - 'vix': VIX data (for F18)
    
    Example:
    --------
    >>> data = load_all_essential_data('SPX', '2010-01-01', '2024-12-31')
    >>> volsurf = data['volsurf']
    >>> vix = data['vix']
    """
    print("\n" + "="*70)
    print("📦 LOADING ALL ESSENTIAL DATA FOR PROJECT")
    print("="*70)
    
    with OptionMetricsLoader() as loader:
        data = {
            'volsurf': loader.load_volsurf(ticker, start_date, end_date),
            'secprd': loader.load_secprd(ticker, start_date, end_date),
            'opvold': loader.load_opvold(ticker, start_date, end_date),
            'opprcd': loader.load_opprcd(ticker, start_date, end_date),
            'zerocd': loader.load_zerocd(start_date, end_date),
            'fwdprd': loader.load_forward_price(ticker, start_date, end_date),
            'vix': loader.load_vix(start_date, end_date),
        }
    
    print("\n" + "="*70)
    print("✅ ALL DATA LOADED SUCCESSFULLY")
    print("="*70)
    
    # Print summary
    print("\n📊 Data Summary:")
    for name, df in data.items():
        print(f"  {name:15s}: {len(df):>10,} rows")
    
    return data


# ========================================
# Project Data Loading & Caching Pipeline
# ========================================

def _get_latest_run_folder(base_dir: Path) -> Optional[Path]:
    """
    Find the most recent run folder based on timestamp.
    
    Parameters:
    -----------
    base_dir : Path
        Base directory containing run folders (e.g., data/raw/)
    
    Returns:
    --------
    Path or None : Path to latest run folder, or None if none exist
    """
    if not base_dir.exists():
        return None
    
    run_folders = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith('run_')]
    
    if not run_folders:
        return None
    
    # Sort by folder name (timestamp format ensures correct ordering)
    latest = sorted(run_folders, key=lambda x: x.name, reverse=True)[0]
    return latest


def _create_run_folder(base_dir: Path) -> Path:
    """
    Create a new timestamped run folder.
    
    Parameters:
    -----------
    base_dir : Path
        Base directory to create run folder in (e.g., data/raw/)
    
    Returns:
    --------
    Path : Path to newly created run folder
    """
    from datetime import datetime
    
    # Create timestamp: run_YYYYMMDD_HHMMSS
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_folder = base_dir / f'run_{timestamp}'
    run_folder.mkdir(parents=True, exist_ok=True)
    
    return run_folder


def _save_dataset(df: pd.DataFrame, filepath: Path, save_format: str = 'parquet'):
    """
    Save a DataFrame to disk.
    
    Parameters:
    -----------
    df : DataFrame
        Data to save
    filepath : Path
        File path (without extension)
    save_format : str
        'parquet' or 'csv'
    """
    if save_format == 'parquet':
        df.to_parquet(f"{filepath}.parquet", index=False, engine='pyarrow')
    elif save_format == 'csv':
        df.to_csv(f"{filepath}.csv", index=False)
    else:
        raise ValueError(f"Unsupported format: {save_format}. Use 'parquet' or 'csv'")


def _load_dataset(filepath: Path, save_format: str = 'parquet') -> pd.DataFrame:
    """
    Load a DataFrame from disk.
    
    Parameters:
    -----------
    filepath : Path
        File path (without extension)
    save_format : str
        'parquet' or 'csv'
    
    Returns:
    --------
    DataFrame : Loaded data
    """
    if save_format == 'parquet':
        return pd.read_parquet(f"{filepath}.parquet", engine='pyarrow')
    elif save_format == 'csv':
        return pd.read_csv(f"{filepath}.csv")
    else:
        raise ValueError(f"Unsupported format: {save_format}. Use 'parquet' or 'csv'")


def load_and_save_project_data(
    start_date: str,
    end_date: str,
    ticker: str = 'SPX',
    mode: str = 'new',
    wrds_username: Optional[str] = None,
    save_format: str = 'parquet'
) -> dict:
    """
    Load all 7 essential datasets for the project and cache them to disk.
    
    This is the main data loading function for Task 1.2. It handles:
    - Loading all data sources from WRDS
    - Saving to timestamped run folders
    - Reusing previously loaded data
    
    Parameters:
    -----------
    start_date : str
        Start date for all datasets (YYYY-MM-DD format)
    end_date : str
        End date for all datasets (YYYY-MM-DD format)
    ticker : str, optional
        Ticker symbol to load (default: 'SPX')
    mode : str, optional
        'new' = Load fresh data from WRDS and save to new run folder
        'last' = Load from most recent run folder (no WRDS connection)
        Default: 'new'
    wrds_username : str, optional
        WRDS username (only needed if mode='new')
    save_format : str, optional
        'parquet' (default, faster, smaller) or 'csv' (human-readable)
    
    Returns:
    --------
    dict : Dictionary containing all 7 datasets:
        - 'vix': CBOE VIX data
        - 'volsurf': Volatility surface
        - 'opprcd': Option prices
        - 'secprd': Security prices
        - 'opvold': Option volume
        - 'zerocd': Zero coupon curve
        - 'fwdprd': Forward prices
    
    Examples:
    ---------
    >>> # Load fresh data from WRDS (Task 1.2)
    >>> data = load_and_save_project_data(
    ...     start_date='2020-01-01',
    ...     end_date='2023-12-31',
    ...     ticker='SPX',
    ...     mode='new',
    ...     wrds_username='your_username'
    ... )
    
    >>> # Reuse last loaded data (much faster!)
    >>> data = load_and_save_project_data(
    ...     start_date='2020-01-01',  # Must match last run
    ...     end_date='2023-12-31',
    ...     ticker='SPX',
    ...     mode='last'
    ... )
    
    Notes:
    ------
    - Data is saved to: data/raw/run_YYYYMMDD_HHMMSS/
    - Parquet format is recommended (10x faster than CSV, smaller files)
    - Use mode='last' for rapid iteration during feature engineering
    """
    # Setup paths
    project_root = Path(__file__).parent.parent.parent
    raw_data_dir = project_root / 'data' / 'raw'
    
    print("="*70)
    print("📦 PROJECT DATA LOADING PIPELINE")
    print("="*70)
    print(f"Ticker:      {ticker}")
    print(f"Date Range:  {start_date} to {end_date}")
    print(f"Mode:        {mode.upper()}")
    print(f"Format:      {save_format.upper()}")
    print("="*70)
    
    # ========================================
    # MODE: LAST (Load from cached data)
    # ========================================
    if mode == 'last':
        print("\n🔄 Mode: LAST - Loading from most recent run...\n")
        
        latest_run = _get_latest_run_folder(raw_data_dir)
        
        if latest_run is None:
            raise FileNotFoundError(
                "❌ No previous run folders found in data/raw/\n"
                "   Use mode='new' to load fresh data from WRDS"
            )
        
        print(f"📁 Found latest run: {latest_run.name}")
        
        # Load all datasets
        dataset_names = ['vix', 'volsurf', 'opprcd', 'secprd', 'opvold', 'zerocd', 'fwdprd', 'taq_1min']

        data = {}
        
        for name in dataset_names:
            filepath = latest_run / name
            try:
                print(f"  Loading {name:12s}...", end=" ")
                df = _load_dataset(filepath, save_format)
                data[name] = df
                print(f"✓ {len(df):>10,} rows")
            except FileNotFoundError:
                print(f"✗ NOT FOUND")
                raise FileNotFoundError(f"Dataset '{name}' not found in {latest_run}")
        
        print("\n" + "="*70)
        print("✅ DATA LOADED FROM CACHE")
        print("="*70)
        
        return data
    
    # ========================================
    # MODE: NEW (Load from WRDS and save)
    # ========================================
    elif mode == 'new':
        print("\n🔄 Mode: NEW - Loading fresh data from WRDS...\n")
        
        # Create new run folder
        run_folder = _create_run_folder(raw_data_dir)
        print(f"📁 Created run folder: {run_folder.name}\n")
        
        # Load and save each dataset incrementally (safer if crashes)
        print("🔗 Connecting to WRDS and loading data...\n")
        print("💾 Each dataset will be saved immediately after loading\n")
        print("="*70)
        
        data = {}
        
        with OptionMetricsLoader() as loader:
            # Define dataset loading order
            datasets_to_load = [
                ('vix', lambda: loader.load_vix(start_date, end_date)),
                ('volsurf', lambda: loader.load_volsurf(ticker, start_date, end_date)),
                ('secprd', lambda: loader.load_secprd(ticker, start_date, end_date)),
                ('opvold', lambda: loader.load_opvold(ticker, start_date, end_date)),
                ('zerocd', lambda: loader.load_zerocd(start_date, end_date)),
                ('fwdprd', lambda: loader.load_forward_price(ticker, start_date, end_date)),
                ('taq_1min', lambda: loader.load_taq_1min('SPY', start_date, end_date)), 
                ('opprcd', lambda: loader.load_opprcd(ticker, start_date, end_date)),  # Load last (slowest)
            ]
            
            for name, load_func in datasets_to_load:
                # Load the dataset
                df = load_func()
                data[name] = df
                
                # Save immediately
                filepath = run_folder / name
                print(f"\n💾 Saving {name:12s}...", end=" ")
                _save_dataset(df, filepath, save_format)
                
                # Get file size
                if save_format == 'parquet':
                    file_size = (filepath.parent / f"{filepath.name}.parquet").stat().st_size
                else:
                    file_size = (filepath.parent / f"{filepath.name}.csv").stat().st_size
                
                size_mb = file_size / (1024 * 1024)
                print(f"✓ {size_mb:>6.2f} MB ({len(df):,} rows)")
        
        print("\n" + "="*70)
        
        # Save metadata
        metadata_file = run_folder / 'metadata.txt'
        with open(metadata_file, 'w') as f:
            from datetime import datetime
            f.write(f"Project Data Loading - Task 1.2\n")
            f.write(f"{'='*50}\n")
            f.write(f"Loaded:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Ticker:     {ticker}\n")
            f.write(f"Start Date: {start_date}\n")
            f.write(f"End Date:   {end_date}\n")
            f.write(f"Format:     {save_format}\n")
            f.write(f"{'='*50}\n\n")
            f.write("Datasets:\n")
            for name, df in data.items():
                f.write(f"  {name:12s}: {len(df):>10,} rows\n")
        
        print(f"\n✓ Metadata saved: metadata.txt")
        print(f"\n📂 All data saved to: {run_folder.relative_to(project_root)}")
        
        print("\n" + "="*70)
        print("✅ DATA LOADED AND SAVED SUCCESSFULLY")
        print("="*70)
        
        return data
    
    else:
        raise ValueError(f"Invalid mode: '{mode}'. Use 'new' or 'last'")
