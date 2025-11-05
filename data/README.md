# OptionMetrics Data Migration Files

This directory contains SQL migration files and Python utilities for loading OptionMetrics data from WRDS (Wharton Research Data Services).

## Overview

The data loader is designed to work with the OptionMetrics North America library, focusing on:
- **Product**: optionm_all
- **Library**: optionm
- Filtering capabilities by: start_date, end_date, and ticker
- **Auto-save**: Automatically saves loaded data to timestamped run folders

## Files

### SQL Migration Files (in `migrations/` subdirectory)

- **`migrations/optionm_idxdvd.sql`**: Query for Index Dividend Yield data
  - Source: `optionm.idxdvd` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains dividend yield information for securities
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_zerocd.sql`**: Query for Zero Coupon Yield Curve data
  - Source: `optionm.zerocd` table
  - Date Range: 1996-01-02 to 2023-08-31
  - Contains continuously compounded zero-coupon interest rates
  - Filters: start_date, end_date

- **`migrations/optionm_fwdprd.sql`**: Query for Forward Price data
  - Source: `optionm.fwdprd` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains forward prices for options
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_opvold.sql`**: Query for Option Volume data
  - Source: `optionm.opvold` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains option volume and open interest data
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_volhist.sql`**: Query for Historical Volatility data
  - Source: `optionm.volhist` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains calculated realized volatility from historical prices
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_standardopts.sql`**: Query for Standardized Options data
  - Source: `optionm.standardopts` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains interpolated option prices, Greeks (delta, gamma, theta, vega), and implied volatility
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_opprcd.sql`**: Query for Option Prices data (Individual Contracts)
  - Source: `optionm.opprcd` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains all individual option contracts with prices, Greeks, volume, and specifications
  - Filters: start_date, end_date, ticker
  - **NOTE**: This is the largest table - use specific date ranges

- **`migrations/optionm_volsurf.sql`**: Query for Volatility Surface data
  - Source: `optionm.volsurf` table
  - Date Range: 1996-01-04 to 2023-08-31
  - Contains interpolated implied volatility across deltas and maturities for volatility smile/skew analysis
  - Filters: start_date, end_date, ticker

- **`migrations/optionm_distrd.sql`**: Query for Dividend Distribution History
  - Source: `optionm.distrd` table
  - Date Range: 1900-01-01 to 2029-12-19
  - Contains comprehensive dividend payment information including cash distributions, stock dividends, splits, and corporate actions
  - Filters: start_date (on ex_date), end_date, ticker

- **`migrations/optionm_secnmd.sql`**: Query for Security Names and Descriptions
  - Source: `optionm.secnmd` table
  - Contains security metadata including ticker symbols, CUSIPs, company descriptions, and classifications
  - Filters: start_date (on effect_date), end_date, ticker

- **`migrations/optionm_exchgd.sql`**: Query for Exchange Listing History
  - Source: `optionm.exchgd` table
  - Date Range: 1996-01-01 to 2024-01-05
  - Contains exchange listing changes, additions, deletions, and status updates
  - Filters: start_date (on effect_date), end_date, ticker

- **`migrations/optionm_secprd.sql`**: Query for Security Prices
  - Source: `optionm.secprd` table
  - Date Range: 1996-01-02 to 2023-08-31
  - Contains daily OHLC prices, volume, returns, adjustment factors, and shares outstanding
  - Filters: start_date, end_date, ticker

### Python Modules (in `functions/` directory)

- **`functions/data_loader.py`**: Main data loading utilities
- **`functions/__init__.py`**: Package initialization
- **`functions/example_usage.py`**: Example scripts demonstrating usage

## Usage

### Method 1: Using the Loader Class (Recommended for multiple queries)

```python
from functions import OptionMetricsLoader

# Create loader instance (connection managed manually)
loader = OptionMetricsLoader()

# Load dividend yield data
df = loader.load_idxdvd(
    start_date='2020-01-01',
    end_date='2023-12-31',
    ticker='SPX'  # Use '%' for all tickers
)

# Get available tickers in date range
tickers = loader.get_available_tickers(
    start_date='2020-01-01',
    end_date='2023-12-31'
)

# Close connection when done
loader.close()
```

### Method 2: Using Context Manager (Recommended)

```python
from functions import OptionMetricsLoader

# Connection automatically closed when done
with OptionMetricsLoader() as loader:
    df = loader.load_idxdvd(
        start_date='2020-01-01',
        end_date='2023-12-31',
        ticker='SPX'
    )
    print(df.head())
```

### Method 3: Convenience Function (Quick one-off queries)

```python
from functions import load_idxdvd

# Load data without managing connection (auto-saves by default)
df = load_idxdvd(
    start_date='2020-01-01',
    end_date='2023-12-31',
    ticker='SPX'
)
# Data is automatically saved to: run/run_YYYYMMDD_HHMMSS/

# Or disable auto-save
df = load_idxdvd(
    start_date='2020-01-01',
    end_date='2023-12-31',
    ticker='SPX',
    auto_save=False
)
```

## Auto-Save Feature

By default, all loaded data is automatically saved to a timestamped run folder:

### Directory Structure
```
run/
└── run_20231104_143022/          # Timestamped run folder
    ├── run_metadata.json          # Metadata about the run
    ├── idxdvd_SPX_20200101_20231231.csv    # Saved data
    └── idxdvd_all_20200101_20200131.csv    # Another dataset
```

### Metadata File
Each run folder contains a `run_metadata.json` file with:
- Run timestamp
- WRDS username
- List of all datasets loaded with:
  - Dataset name
  - File name and format
  - Number of rows and columns
  - Parameters used
  - Load timestamp

### Disabling Auto-Save

If you don't want to save data automatically:

```python
# Using the loader class
loader = OptionMetricsLoader(auto_save=False)

# Using the convenience function
df = load_idxdvd('2020-01-01', '2023-12-31', 'SPX', auto_save=False)
```

## Data Dictionary

### idxdvd Table (Index Dividend Yield)

| Variable Name | Type | Description |
|---------------|------|-------------|
| cusip | str | CUSIP Number |
| ticker | str | Ticker Symbol |
| sic | str | SIC Code |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | The Type of Security |
| industry_group | float | Industry Group |
| secid | float | Security ID |
| date | datetime | Date of the Dividend Yield |
| expiration | datetime | Expiration Date |
| rate | float | Dividend Yield |

### zerocd Table (Zero Coupon Yield Curve)

| Variable Name | Type | Description |
|---------------|------|-------------|
| date | datetime | Date of this Zero Curve |
| days | float | Days to Maturity |
| rate | float | Continuously Compounded Zero-Coupon Interest Rate |

### fwdprd Table (Forward Price)

| Variable Name | Type | Description |
|---------------|------|-------------|
| secid | float | Security ID |
| date | datetime | The Date for this price record |
| expiration | datetime | The expiration date of the option |
| amsettlement | float | AM Settlement Flag |
| forwardprice | float | Forward Price |
| div_convention | str | Method of Incorporating Dividends Into the Option Calculations |
| exercise_style | str | (A)merican, (E)uropean, or ? |
| am_set_flag | str | AM Settlement Flag |
| cusip | str | CUSIP Number |
| ticker | str | Ticker Symbol |
| sic | str | SIC Code |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | The Type of Security |
| industry_group | float | Industry Group |
| issuer | str | Description of the Issuing Company |

### opvold Table (Option Volume)

| Variable Name | Type | Description |
|---------------|------|-------------|
| date | datetime | Date of this option volume |
| cusip | str | CUSIP |
| ticker | str | Ticker |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |
| cp_flag | str | Call/Put Flag |
| volume | float | Volume |
| open_interest | float | Open Interest |

### volhist Table (Historical Volatility)

| Variable Name | Type | Description |
|---------------|------|-------------|
| date | datetime | Date of this volatility calculation |
| cusip | str | CUSIP |
| ticker | str | Ticker |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |
| days | float | Days (lookback period for volatility calculation) |
| volatility | float | Calculated Realized Volatility |

### standardopts Table (Standardized Options)

| Variable Name | Type | Description |
|---------------|------|-------------|
| date | datetime | Date of this option record |
| cp_flag | str | Call/Put Flag |
| days | float | Days to Expiration |
| forward_price | float | Forward Price |
| strike_price | float | Strike Price (Currently, Equal to Forward Price) |
| premium | float | Interpolated Premium |
| cusip | str | CUSIP |
| ticker | str | Ticker |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |
| impl_volatility | float | Implied Volatility |
| delta | float | Delta |
| gamma | float | Gamma |
| theta | float | Theta |
| vega | float | Vega/Kappa |

### opprcd Table (Option Prices - Individual Contracts)

**Note:** This table contains 38 variables for each individual option contract. Key variables include:

**Identification & Dates:**
- secid, optionid, date, exdate, last_date, symbol, root, suffix

**Contract Specifications:**
- cp_flag (Call/Put), strike_price, ticker, cusip, contract_size, exercise_style

**Prices:**
- best_bid, best_offer, forward_price

**Greeks:**
- delta, gamma, vega, theta, impl_volatility

**Market Activity:**
- volume, open_interest

**Additional:**
- div_convention, am_set_flag, ss_flag, cfadj, sic, index_flag, exchange_d, class, issue_type, industry_group, issuer

For complete variable list, see `data/migrations/optionm_opprcd.sql`

### volsurf Table (Volatility Surface)

| Variable Name | Type | Description |
|---------------|------|-------------|
| date | datetime | Date of this volatility surface |
| ticker | str | Ticker |
| cusip | str | CUSIP |
| days | float | Days to Expiration |
| delta | float | Delta |
| cp_flag | str | Call/Put Flag |
| impl_volatility | float | Interpolated Implied Volatility |
| impl_strike | float | Implied Strike Price |
| impl_premium | float | Implied Premium |
| dispersion | float | Dispersion |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |

### distrd Table (Dividend Distribution History)

| Variable Name | Type | Description |
|---------------|------|-------------|
| cusip | str | CUSIP |
| ticker | str | Ticker |
| ex_date | datetime | Ex-Distribution Date or Ex-Dividend Date |
| amount | float | Cash Distribution Amount in Dollar |
| distr_type | str | Type of Distribution |
| frequency | str | Payment Frequency |
| declare_date | datetime | Declaration Date for the Distribution |
| payment_date | datetime | Payment Date for the Distribution |
| adj_factor | float | Adjustment to the Security's Price |
| seq_num | float | Sequence Number for Multiple Distributions |
| link_secid | float | For M&A, the Security ID for the Acquiring company |
| currency | str | ISO Code of Currency of the Cash Dist. |
| approx_flag | str | 1-Amount is Approximate |
| cancel_flag | str | 1-Distribution was Canceled |
| liquid_flag | str | 1-Distribution Is a Partial or Total Liquidating Distribution |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |

### secnmd Table (Security Names and Descriptions)

| Variable Name | Type | Description |
|---------------|------|-------------|
| ticker | str | Ticker |
| cusip | str | CUSIP |
| sic | str | SIC Code |
| effect_date | datetime | Effective Date |
| class | str | Class Designator |
| issue | str | Description of the Issue |
| issuer | str | Description of the Issuing Company |

### exchgd Table (Exchange Listing History)

| Variable Name | Type | Description |
|---------------|------|-------------|
| cusip | str | CUSIP |
| ticker | str | Ticker |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |
| seq_num | float | Sequence Number for Multiple Exchange Changes |
| effect_date | datetime | Effective Date |
| status | str | Security's Status |
| exchange | str | Exchange Added or Delete |
| add_del | str | *-Exchange Added. Blank-Exchange Was Deleted |
| exch_flag | str | Primary Exchange for the Issue After the Change |

### secprd Table (Security Prices)

| Variable Name | Type | Description |
|---------------|------|-------------|
| cusip | str | CUSIP |
| ticker | str | Ticker |
| date | datetime | The Date for this Price Record |
| sic | str | SIC |
| index_flag | str | Index Flag |
| exchange_d | float | Exchange Designator |
| class | str | Class Designator |
| issue_type | str | Issue Type |
| industry_group | float | Industry Group |
| open | float | Open Price |
| high | float | Ask/High |
| low | float | Bid/Low |
| close | float | Close Price |
| volume | float | Volume |
| return | float | Return |
| cfadj | float | Cumulative Adjustment Factor |
| shrout | float | Shares Outstanding |
| cfret | float | Cumulative Total Return Factor |

## Filtering Examples

### Load data for a specific ticker
```python
df = load_idxdvd('2020-01-01', '2023-12-31', ticker='SPX')
```

### Load data for all tickers
```python
df = load_idxdvd('2020-01-01', '2023-12-31', ticker='%')
```

### Load data for tickers matching a pattern
```python
# All tickers starting with 'SP'
df = load_idxdvd('2020-01-01', '2023-12-31', ticker='SP%')
```

### Load zero coupon yield curve data
```python
from functions import load_zerocd

# Load zero curve data (no ticker needed)
df = load_zerocd('2020-01-01', '2023-12-31')
```

### Load forward price data
```python
from functions import load_fwdprd

# Load forward prices for SPX
df = load_fwdprd('2020-01-01', '2023-12-31', 'SPX')
```

### Load option volume data
```python
from functions import load_opvold

# Load option volume and open interest for SPX
df = load_opvold('2020-01-01', '2023-12-31', 'SPX')

# Analyze call vs put volume
calls = df[df['cp_flag'] == 'C']
puts = df[df['cp_flag'] == 'P']
```

### Load historical volatility data
```python
from functions import load_volhist

# Load historical volatility for SPX
df = load_volhist('2020-01-01', '2023-12-31', 'SPX')

# Analyze different volatility windows
vol_30d = df[df['days'] == 30]
vol_60d = df[df['days'] == 60]
vol_90d = df[df['days'] == 90]
```

### Load standardized options data (Greeks and implied volatility)
```python
from functions import load_standardopts

# Load option Greeks and implied volatility for SPX
df = load_standardopts('2020-01-01', '2023-12-31', 'SPX')

# Analyze calls vs puts
calls = df[df['cp_flag'] == 'C']
puts = df[df['cp_flag'] == 'P']

# Get 30-day ATM options
atm_30d = df[df['days'] == 30]

# Analyze Greeks for hedging
print(f"Average Delta (Calls): {calls['delta'].mean()}")
print(f"Average Gamma: {df['gamma'].mean()}")
```

### Load individual option contracts (complete option chain)
```python
from functions import load_opprcd

# Load individual option contracts for SPX
# NOTE: Use specific date ranges to manage data size
df = load_opprcd('2020-01-01', '2020-01-31', 'SPX')

# Analyze specific expiration
expiry = '2020-01-17'
options_chain = df[df['exdate'] == expiry]

# Filter by moneyness
df['moneyness'] = df['strike_price'] / (df['forward_price'] * 1000)
atm_options = df[(df['moneyness'] >= 0.95) & (df['moneyness'] <= 1.05)]

# Get bid-ask spreads
df['spread'] = df['best_offer'] - df['best_bid']
df['spread_pct'] = df['spread'] / ((df['best_bid'] + df['best_offer']) / 2) * 100
```

### Load volatility surface (smile/skew analysis)
```python
from functions import load_volsurf

# Load volatility surface for SPX
df = load_volsurf('2020-01-01', '2023-12-31', 'SPX')

# Analyze volatility skew for specific maturity
days_30 = df[df['days'] == 30]

# Plot volatility smile
import matplotlib.pyplot as plt
plt.plot(days_30['delta'], days_30['impl_volatility'])
plt.xlabel('Delta')
plt.ylabel('Implied Volatility')
plt.title('30-Day Volatility Smile')

# Compare call vs put volatility
calls = df[df['cp_flag'] == 'C']
puts = df[df['cp_flag'] == 'P']
```

### Load dividend distribution history
```python
from functions import load_distrd

# Load dividend distributions for AAPL
df = load_distrd('2020-01-01', '2023-12-31', 'AAPL')

# Filter for regular cash dividends
cash_div = df[df['distr_type'] == 'D']

# Analyze dividend frequency and amounts
print(f"Total dividends: {len(cash_div)}")
print(f"Average dividend: ${cash_div['amount'].mean():.2f}")

# Find ex-dividend dates for dividend capture strategy
upcoming_ex_dates = df[df['ex_date'] > '2023-01-01']['ex_date']

# Check for special distributions (splits, M&A, etc.)
special = df[df['distr_type'] != 'D']
```

### Load security names and descriptions (metadata)
```python
from functions import load_secnmd

# Load security metadata for SPX
df = load_secnmd('2020-01-01', '2023-12-31', 'SPX')

# View company information
print(f"Issuer: {df['issuer'].iloc[0]}")
print(f"Issue: {df['issue'].iloc[0]}")
print(f"CUSIP: {df['cusip'].iloc[0]}")

# Map tickers to CUSIPs
ticker_cusip_map = df[['ticker', 'cusip']].drop_duplicates()

# Load all securities for a date range (useful for building universes)
all_securities = load_secnmd('2023-01-01', '2023-01-01', '%')
print(f"Total securities: {len(all_securities)}")
```

### Load exchange listing history
```python
from functions import load_exchgd

# Load exchange listing changes for a security
df = load_exchgd('2020-01-01', '2023-12-31', 'AAPL')

# Track exchange additions
additions = df[df['add_del'] == '*']
print(f"Exchange additions: {len(additions)}")

# Track exchange deletions
deletions = df[df['add_del'].isna() | (df['add_del'] == '')]
print(f"Exchange deletions: {len(deletions)}")

# View primary exchange changes
primary_changes = df[df['exch_flag'].notna()]
print(f"Primary exchange: {primary_changes['exchange'].iloc[-1]}")

# Monitor status changes
status_changes = df.groupby('status').size()
print(status_changes)
```

### Load security prices (OHLC data)
```python
from functions import load_secprd

# Load daily prices for SPX
df = load_secprd('2020-01-01', '2023-12-31', 'SPX')

# Calculate daily returns
df['daily_return'] = df['close'].pct_change()

# Calculate adjusted prices using cumulative adjustment factor
df['adj_close'] = df['close'] * df['cfadj']

# Calculate market cap (approximate)
df['market_cap'] = df['close'] * df['shrout']

# Analyze volatility
print(f"Average daily return: {df['daily_return'].mean():.4%}")
print(f"Daily volatility: {df['daily_return'].std():.4%}")
print(f"Annualized volatility: {df['daily_return'].std() * (252**0.5):.4%}")

# Get price summary
print(f"Period High: ${df['high'].max():.2f}")
print(f"Period Low: ${df['low'].min():.2f}")
print(f"Average Volume: {df['volume'].mean():.0f}")
```

## WRDS Authentication

The loader uses the standard WRDS authentication methods:

1. **pgpass file** (recommended for automated workflows)
2. **Interactive prompt** (if no pgpass file exists)
3. **Explicit username**:
   ```python
   loader = OptionMetricsLoader(wrds_username='your_username')
   ```

For more information on WRDS authentication, see: https://wrds-www.wharton.upenn.edu/pages/support/programming-wrds/programming-python/python-wrds-cloud/

## Requirements

See `requirements.txt` in the project root:
- wrds>=3.1.0
- pandas>=1.3.0
- sqlalchemy>=1.4.0
- psycopg2-binary>=2.9.0

## Adding New Tables

To add new OptionMetrics tables:

1. Create a new SQL file in `data/migrations/` (e.g., `migrations/optionm_newtable.sql`) with:
   - Header comments documenting the table
   - Parameterized query with `{start_date}`, `{end_date}`, `{ticker}`
   - Column comments with descriptions

2. Add a corresponding method to `OptionMetricsLoader` class in `functions/data_loader.py`:
   ```python
   def load_newtable(self, start_date, end_date, ticker='%'):
       sql_template = self._load_sql_template('optionm_newtable.sql')
       sql_query = sql_template.format(
           start_date=start_date,
           end_date=end_date,
           ticker=ticker
       )
       return self._execute_query(sql_query)
   ```

3. Update the `functions/__init__.py` to export the new function if needed.

## Notes

- All dates should be in 'YYYY-MM-DD' format
- The ticker parameter supports SQL LIKE patterns (%, _)
- Date columns are automatically converted to pandas datetime objects
- The loader respects WRDS data access permissions

