# Functions Package

This directory contains Python utilities for loading and processing OptionMetrics data from WRDS.

## Overview

The functions package provides a clean interface to query OptionMetrics data using SQL templates stored in `data/migrations/`. The package handles:
- WRDS connection management
- SQL template loading and parameterization
- Data type conversions
- Query execution

## Files

- **`data_loader.py`**: Main data loading module with `OptionMetricsLoader` class
- **`__init__.py`**: Package exports for easy imports
- **`example_usage.py`**: Example scripts demonstrating various use cases

## Quick Start

### Basic Usage

```python
from functions import load_idxdvd

# Load dividend yield data for SPX (auto-saves to run folder by default)
df = load_idxdvd(
    start_date='2020-01-01',
    end_date='2023-12-31',
    ticker='SPX'
)
# Output: Data saved to: run/run_20231104_143022/idxdvd_SPX_20200101_20231231.csv

print(df.head())
```

### Using Context Manager (Recommended for Multiple Queries)

```python
from functions import OptionMetricsLoader

# With auto-save enabled (default)
with OptionMetricsLoader() as loader:
    # All queries in this session save to the same run folder
    spx_data = loader.load_idxdvd('2020-01-01', '2023-12-31', 'SPX')
    tickers = loader.get_available_tickers('2020-01-01', '2023-12-31')
    all_data = loader.load_idxdvd('2020-01-01', '2020-01-31', '%')

# Without auto-save
with OptionMetricsLoader(auto_save=False) as loader:
    # Data loaded but not saved
    spx_data = loader.load_idxdvd('2020-01-01', '2023-12-31', 'SPX')
```

## API Reference

### OptionMetricsLoader

Main class for loading OptionMetrics data.

**Constructor:**
```python
OptionMetricsLoader(wrds_username=None, auto_save=True)
```
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), automatically saves loaded data to run folders

**Methods:**
- `connect()`: Establish WRDS connection
- `close()`: Close WRDS connection
- `load_idxdvd(start_date, end_date, ticker='%')`: Load index dividend yield data
- `load_zerocd(start_date, end_date)`: Load zero coupon yield curve data
- `load_fwdprd(start_date, end_date, ticker='%')`: Load forward price data
- `load_opvold(start_date, end_date, ticker='%')`: Load option volume data
- `load_volhist(start_date, end_date, ticker='%')`: Load historical volatility data
- `load_standardopts(start_date, end_date, ticker='%')`: Load standardized options data (Greeks and implied vol)
- `load_opprcd(start_date, end_date, ticker='%')`: Load individual option contract prices (largest table)
- `load_volsurf(start_date, end_date, ticker='%')`: Load volatility surface data (smile/skew analysis)
- `load_distrd(start_date, end_date, ticker='%')`: Load dividend distribution history
- `load_secnmd(start_date, end_date, ticker='%')`: Load security names and descriptions (metadata)
- `load_exchgd(start_date, end_date, ticker='%')`: Load exchange listing history
- `load_secprd(start_date, end_date, ticker='%')`: Load security prices (OHLC, volume, returns)
- `get_available_tickers(start_date, end_date, library='idxdvd')`: Get list of available tickers

**Context Manager:**
```python
with OptionMetricsLoader() as loader:
    # loader automatically connects
    df = loader.load_idxdvd('2020-01-01', '2020-12-31', 'SPX')
    # connection automatically closes, data automatically saved
```

**Auto-Save Behavior:**
When `auto_save=True` (default):
- Creates a timestamped folder: `run/run_YYYYMMDD_HHMMSS/`
- Saves each loaded dataset as CSV
- Creates a metadata file tracking all loaded datasets
- All queries in the same loader instance save to the same run folder

### Convenience Functions

**`load_idxdvd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading idxdvd data without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_zerocd(start_date, end_date, wrds_username=None, auto_save=True)`**

Quick function for loading zero coupon yield curve data without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_fwdprd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading forward price data without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_opvold(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading option volume data without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_volhist(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading historical volatility data without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_standardopts(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading standardized options data (Greeks and implied volatility) without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_opprcd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading individual option contract prices without managing connections manually.

**NOTE**: This is the largest table. Use specific date ranges to manage data size.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_volsurf(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading volatility surface data (interpolated implied volatility across deltas and maturities) without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_distrd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading dividend distribution history without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD') - Filters on ex_date
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_secnmd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading security names and descriptions without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD') - Filters on effect_date
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_exchgd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading exchange listing history without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD') - Filters on effect_date
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

**`load_secprd(start_date, end_date, ticker='%', wrds_username=None, auto_save=True)`**

Quick function for loading security prices without managing connections manually.

**Parameters:**
- `start_date`: Start date (format: 'YYYY-MM-DD')
- `end_date`: End date (format: 'YYYY-MM-DD')
- `ticker`: Ticker symbol or pattern (default: '%' for all)
- `wrds_username`: Optional WRDS username
- `auto_save`: If True (default), saves data to run folder

## Running Examples

To run the example scripts:

```bash
cd functions
python example_usage.py
```

Make sure to uncomment the example functions you want to run in the `__main__` block.

## Adding New Data Loaders

To add support for a new OptionMetrics table:

1. **Create SQL migration file** in `data/migrations/`:
   ```sql
   -- data/migrations/optionm_newtable.sql
   SELECT
       column1,
       column2
   FROM optionm.newtable
   WHERE date >= '{start_date}'
       AND date <= '{end_date}'
       AND ticker LIKE '{ticker}';
   ```

2. **Add method to OptionMetricsLoader**:
   ```python
   def load_newtable(self, start_date, end_date, ticker='%'):
       """Load data from newtable."""
       sql_template = self._load_sql_template('optionm_newtable.sql')
       sql_query = sql_template.format(
           start_date=start_date,
           end_date=end_date,
           ticker=ticker
       )
       df = self._execute_query(sql_query)
       
       # Add any data type conversions
       if 'date' in df.columns:
           df['date'] = pd.to_datetime(df['date'])
       
       return df
   ```

3. **Export in __init__.py** (optional):
   ```python
   from .data_loader import OptionMetricsLoader, load_idxdvd, load_newtable
   __all__ = ['OptionMetricsLoader', 'load_idxdvd', 'load_newtable']
   ```

## Auto-Save Feature

The data loader automatically saves all loaded datasets to timestamped run folders:

### Run Folder Structure
```
run/
└── run_20231104_143022/
    ├── run_metadata.json                      # Run metadata
    ├── idxdvd_SPX_20200101_20231231.csv      # Dataset 1
    └── idxdvd_all_20200101_20200131.csv      # Dataset 2
```

### Metadata File
The `run_metadata.json` file contains:
```json
{
  "created_at": "2023-11-04T14:30:22.123456",
  "wrds_username": "default",
  "datasets": [
    {
      "dataset": "idxdvd",
      "file": "idxdvd_SPX_20200101_20231231.csv",
      "format": "csv",
      "rows": 1250,
      "columns": ["cusip", "ticker", "date", "rate", ...],
      "parameters": {
        "start_date": "2020-01-01",
        "end_date": "2023-12-31",
        "ticker": "SPX"
      },
      "loaded_at": "2023-11-04T14:30:25.456789"
    }
  ]
}
```

### Disabling Auto-Save
```python
# Disable for entire session
with OptionMetricsLoader(auto_save=False) as loader:
    df = loader.load_idxdvd('2020-01-01', '2023-12-31', 'SPX')

# Or for a single query
df = load_idxdvd('2020-01-01', '2023-12-31', 'SPX', auto_save=False)
```

## Project Structure

```
MATH60610A-option-strategy/
├── data/
│   ├── migrations/           # SQL query templates
│   │   └── optionm_idxdvd.sql
│   └── README.md
├── functions/                # Python utilities (you are here)
│   ├── __init__.py
│   ├── data_loader.py
│   ├── example_usage.py
│   └── README.md
├── run/                      # Auto-generated run folders (gitignored)
│   └── run_YYYYMMDD_HHMMSS/
└── requirements.txt
```

## Dependencies

See `requirements.txt` in project root:
- wrds>=3.1.0
- pandas>=1.3.0
- sqlalchemy>=1.4.0
- psycopg2-binary>=2.9.0

## Notes

- All SQL templates use parameterized queries to prevent SQL injection
- Date columns are automatically converted to pandas datetime objects
- The loader respects WRDS authentication configuration (pgpass file)
- SQL templates are loaded from `data/migrations/` directory

