# Implementation Checklist: XGBoost Dynamic Hedging Strategy

This document provides a step-by-step implementation guide for the dynamic option hedging strategy. Each task is broken into subtasks with clear inputs, outputs, and dependencies.

---

## Pre-Implementation Status

### ✅ Already Completed (Reusable from existing codebase)

| Component | File | Description |
|-----------|------|-------------|
| **Daily Betas (β₁-β₅)** | `src/models/surface.py` | `OptimalSurfaceModeler` outputs daily surface parameters |
| **Realized Volatility** | `src/features/realized.py` | `RealizedVolCalculator` computes RVol from TAQ 1-min data |
| **VIX Data** | `src/data/pipeline.py` | VIX loaded via `DataPipeline` |
| **Option Universe** | `src/features/universe.py` | `UniverseSelector` filters options (can be adapted) |
| **Black-Scholes** | `src/models/surface.py` | `black_scholes_price()` function available |

### ❌ Not Needed (From previous approach)

| File | Reason |
|------|--------|
| `src/deep_hedging/*` | RL approach replaced by XGBoost |
| `src/optimization/solver.py` | CVaR constraint removed |
| `src/simulation/heston.py` | No Monte Carlo simulation needed |
| `src/models/regime.py` | Betas capture regime information |

---

## Phase 1: Data Preparation and Contract Selection

### Task 1.1: Generate Rebalancing Date Schedule ✅ DONE
**Goal**: Create a list of all rebalancing dates (first trading day of each month) from 2010 to 2024.

**Input**: 
- Start date: `2010-01-01`
- End date: `2024-12-31`

**Subtasks**:
- [x] Load the trading calendar from `secprd` table (or use `pandas_market_calendars`)
- [x] Extract all valid trading dates in the range
- [x] For each month, identify the **first trading day** as the rebalancing date
- [x] Store as a list/series: `rebalancing_dates`

**Implementation**:
```python
import pandas as pd

# Get all trading dates from secprd
trading_dates = pd.to_datetime(clean_data['secprd']['date']).sort_values()

# Get first trading day of each month
rebalancing_dates = trading_dates.to_series().groupby(
    [trading_dates.year, trading_dates.month]
).first().values
```

**Output**: 
- `rebalancing_dates`: List of ~180 dates (e.g., `[2010-01-04, 2010-02-01, 2010-03-01, ...]`)

**Validation**:
- [x] Verify exactly 12 rebalancing dates per year
- [x] Verify no weekends/holidays in the list
- [x] Verify dates are first trading day of each month

---

### Task 1.2: Build Contract Selection Logic ✅ DONE
**Goal**: For each monthly rebalancing date, identify the specific ~21-day put option contract to use for hedging.

**Rationale**: We rebalance at the **beginning of each month** but use puts with **~21 business days to expiration** to provide protection until the next monthly rebalancing.

**Status**: ⚠️ **`UniverseSelector` in `src/features/universe.py` does similar filtering** (OTM puts, liquidity checks, moneyness). Needs to be **adapted** to select the **single best contract** per date rather than all valid options.

**Input**:
- `rebalancing_dates` from Task 1.1 (first trading day of each month)
- `opprcd` table (option prices) ← **ALREADY LOADED**
- `secprd` table (SPY spot prices) ← **ALREADY LOADED**

**Subtasks**:
- [x] Basic option filtering (liquidity, OTM, no-arb) ← **DONE in `ContractSelector`**
- [x] Calculate moneyness ← **DONE in `ContractSelector`**
- [x] For each monthly rebalancing date `t`:
  - [x] Get SPY spot price `S_t` from `secprd`
  - [x] Filter `opprcd` for:
    - `date == t`
    - `cp_flag == 'P'` (puts only)
    - `days_to_maturity > 21` (expiry after ~1 month hedge horizon)
  - [x] **Select maturity**: Among options with `days_to_maturity > 21`, find the expiry date closest to 21 days (typically monthly options expiring ~3-4 weeks out)
  - [x] **Select strike**: Among options with that expiry, find the OTM put (`K < S`) with `K/S` closest to 1.0
  - [x] Store: `optionid`, `strike_price`, `exdate`, `days_to_maturity`, `best_bid`, `best_offer`, `impl_volatility`

**Output**:
- `contract_schedule`: DataFrame with columns:
  ```
  | rebal_date | optionid | strike | exdate | days_to_mat | moneyness | put_price | spot_price |
  ```

**Validation**:
- [x] All `days_to_maturity > 21` and typically `< 45` (monthly options)
- [x] All `moneyness < 1.0` (OTM puts)
- [x] All `moneyness > 0.90` (not too deep OTM)
- [x] Exactly one contract per monthly rebalancing date
- [x] No missing contracts for any rebalancing date

---

### Task 1.3: Extract Daily Price Series for Each Contract ✅ DONE
**Goal**: For each selected contract, get daily prices from the monthly rebalancing date until the next month's rebalancing.

**Input**:
- `contract_schedule` from Task 1.2
- `opprcd` table
- `secprd` table
- `rebalancing_dates` from Task 1.1

**Subtasks**:
- [x] For each monthly rebalancing period `[t, t_next_month]`:
  - [x] Get the `optionid` selected at date `t`
  - [x] Determine the next rebalancing date `t_next`
  - [x] Query `opprcd` for all daily prices of this `optionid` from `t` to `t_next`
  - [x] Query `secprd` for SPY daily prices from `t` to `t_next`
  - [x] Merge into a single DataFrame with columns: `date`, `spy_price`, `put_price`
  - [x] Handle missing put prices (use mid-price: `(best_bid + best_offer) / 2`)

**Output**:
- `price_paths`: Dict mapping `rebal_date` → DataFrame of daily prices
  ```python
  {
    '2010-01-04': DataFrame([date, spy_price, put_price]),  # Jan 4 to Feb 1
    '2010-02-01': DataFrame([date, spy_price, put_price]),  # Feb 1 to Mar 1
    ...
  }
  ```

**Validation**:
- [x] Each period has ~20-23 trading days (varies by month)
- [x] No missing SPY prices
- [x] Put prices may have some missing days (handle gracefully)

---

## Phase 2: Target Variable Calculation (Ex-Post Optimization)

### Task 2.1: Implement Portfolio Value Calculator ✅ DONE
**Goal**: Create a function that calculates daily portfolio value given a hedge weight for a monthly period.

**Input**:
- `spy_prices`: Array of daily SPY prices for a monthly period (~20-23 days)
- `put_prices`: Array of daily put prices for a monthly period
- `hedge_weight`: The fraction of initial portfolio allocated to puts (0 to 0.10)

**Subtasks**:
- [ ] Define initial portfolio value: `V_0 = 1.0` (normalized)
- [ ] Calculate initial allocations:
  ```python
  spy_allocation = (1 - hedge_weight) * V_0
  put_allocation = hedge_weight * V_0
  
  n_spy = spy_allocation / spy_prices[0]  # Number of SPY "units"
  n_put = put_allocation / put_prices[0]  # Number of put "units"
  ```
- [ ] Calculate daily portfolio values:
  ```python
  V_t = n_spy * spy_prices[t] + n_put * put_prices[t]
  ```
- [ ] Return array of daily portfolio values

**Output**:
- Function: `calculate_portfolio_values(spy_prices, put_prices, hedge_weight) → np.array`

**Validation**:
- [ ] `V_0 == 1.0` for any hedge weight
- [ ] With `hedge_weight=0`, portfolio value equals SPY returns
- [ ] With `hedge_weight=0.05`, initial put allocation is 5%

---

### Task 2.2: Implement Sharpe Ratio Calculator ✅ DONE
**Goal**: Calculate the Sharpe Ratio for a given portfolio value series.

**Input**:
- `portfolio_values`: Array of daily portfolio values
- `risk_free_rate`: Annual risk-free rate (e.g., 0.02)

**Subtasks**:
- [ ] Calculate daily log returns:
  ```python
  returns = np.log(portfolio_values[1:] / portfolio_values[:-1])
  ```
- [ ] Calculate mean daily return: `mu = np.mean(returns)`
- [ ] Calculate daily volatility: `sigma = np.std(returns, ddof=1)`
- [ ] Calculate daily risk-free rate: `rf_daily = risk_free_rate / 252`
- [ ] Calculate Sharpe Ratio:
  ```python
  sharpe = (mu - rf_daily) / sigma * np.sqrt(252)  # Annualized
  ```
- [ ] Handle edge cases: if `sigma == 0`, return 0 or NaN

**Output**:
- Function: `calculate_sharpe(portfolio_values, rf_rate=0.02) → float`

**Validation**:
- [ ] Higher returns → higher Sharpe
- [ ] Higher volatility → lower Sharpe
- [ ] Returns reasonable values (typically -3 to +3)

---

### Task 2.3: Implement Optimal Hedge Weight Finder ✅ DONE
**Goal**: For each monthly rebalancing period, find the hedge weight that maximizes Sharpe Ratio.

**Input**:
- `spy_prices`: Array for the monthly period (~20-23 trading days)
- `put_prices`: Array for the monthly period
- `w_min`: Minimum hedge weight (0.0)
- `w_max`: Maximum hedge weight (0.10)

**Subtasks**:
- [ ] Define objective function (negative Sharpe for minimization):
  ```python
  def objective(w):
      values = calculate_portfolio_values(spy_prices, put_prices, w)
      return -calculate_sharpe(values)
  ```
- [ ] Use `scipy.optimize.minimize_scalar` with bounds `[w_min, w_max]`
- [ ] Extract optimal weight: `w_opt = result.x`
- [ ] Calculate corresponding Sharpe: `sharpe_opt = -result.fun`
- [ ] Handle optimization failures (return `w_min` as fallback)

**Output**:
- Function: `find_optimal_hedge(spy_prices, put_prices, w_min=0.0, w_max=0.10) → (w_opt, sharpe_opt)`

**Validation**:
- [ ] `w_opt` is within bounds
- [ ] Verify on known scenarios (e.g., crash period should have higher `w_opt`)

---

### Task 2.4: Calculate Target Variable for All Periods ✅ DONE
**Goal**: Compute `w_P*` for every monthly rebalancing date in the dataset.

**Input**:
- `rebalancing_dates` from Task 1.1 (first trading day of each month)
- `price_paths` from Task 1.3
- Functions from Tasks 2.1-2.3

**Subtasks**:
- [ ] Loop through each monthly rebalancing date:
  ```python
  for rebal_date in rebalancing_dates:
      spy_prices = price_paths[rebal_date]['spy_price'].values
      put_prices = price_paths[rebal_date]['put_price'].values
      
      w_opt, sharpe_opt = find_optimal_hedge(spy_prices, put_prices)
      
      results.append({
          'date': rebal_date,
          'w_opt': w_opt,
          'sharpe_opt': sharpe_opt
      })
  ```
- [ ] Store results in DataFrame: `target_df`

**Output**:
- `target_df`: DataFrame with columns `[date, w_opt, sharpe_opt]`
- Expected rows: ~180 (15 years × 12 months)

**Validation**:
- [ ] No NaN values in `w_opt`
- [ ] All `w_opt` in range [0, 0.10]
- [ ] Exactly 12 rows per year
- [ ] Plot distribution of `w_opt` — should be skewed toward low values with spikes during crisis periods (2020, 2022)

---

## Phase 3: Feature Engineering

### Task 3.1: Align Betas to Rebalancing Dates ✅ DONE
**Goal**: Extract the 5 beta values for each rebalancing date from the surface model output.

**Status**: ✅ **Implemented in `src/feature_engineer/beta_features.py`**. Uses `BetaFeatureExtractor` to align daily betas from `OptimalSurfaceModeler` to rebalancing dates.

**Input**:
- `surface_model_params` from main.ipynb (daily betas) ← **ALREADY EXISTS**
- `rebalancing_dates` from Task 1.1

**Subtasks**:
- [x] Ensure `surface_model_params` has a `date` column ← **DONE**
- [ ] Filter to only rebalancing dates:
  ```python
  betas_df = surface_model_params[surface_model_params['date'].isin(rebalancing_dates)]
  ```
- [ ] Select columns: `[date, beta_1, beta_2, beta_3, beta_4, beta_5]`
- [ ] Rename for clarity: `β1` → Level, `β2` → Slope, etc.

**Output**:
- `betas_features`: DataFrame with 5 beta columns for each rebalancing date

**Validation**:
- [ ] Same number of rows as `rebalancing_dates`
- [ ] No missing values

---

### Task 3.2: Extract VIX Features ✅ DONE
**Goal**: Get VIX level and VIX change for each rebalancing date.

**Status**: ✅ **Implemented in `src/feature_engineer/vix_features.py`**. Uses `VIXFeatureExtractor` to extract VIX level, momentum, and z-score features.

**Input**:
- `vix` table from cleaned data ← **ALREADY LOADED**
- `rebalancing_dates` from Task 1.1

**Subtasks**:
- [x] VIX data loaded ← **DONE via pipeline**
- [ ] Filter VIX to rebalancing dates
- [ ] Calculate VIX change (momentum):
  ```python
  vix_df['vix_change'] = vix_df['vix'].pct_change()
  ```
- [ ] For rebalancing dates, get prior 5-day VIX change:
  ```python
  vix_df['vix_change_5d'] = vix_df['vix'].pct_change(5)
  ```

**Output**:
- `vix_features`: DataFrame with `[date, vix, vix_change_5d]`

**Validation**:
- [ ] VIX values in reasonable range (10-80)
- [ ] No missing values on rebalancing dates

---

### Task 3.3: Calculate Realized Volatility Features ✅ DONE
**Goal**: Compute trailing realized volatility for each rebalancing date.

**Status**: ✅ **Implemented in `src/feature_engineer/rvol_features.py`**. Uses `RVolFeatureExtractor` to wrap `RealizedVolCalculator` and add trailing averages.

**Input**:
- `taq_1min` table (1-minute prices) ← **Via existing `RealizedVolCalculator`**
- `rebalancing_dates` from Task 1.1

**Subtasks**:
- [x] Calculate daily realized volatility from high-freq data ← **DONE in `realized.py`**
- [ ] Filter to rebalancing dates
- [ ] Optionally add 63-day trailing average

**Existing Code**:
```python
from src.features.realized import RealizedVolCalculator
rv_df = RealizedVolCalculator().run(clean_data['taq_1min'])
# Returns: DataFrame with [date, rv, rvol]
```

**Output**:
- `rvol_features`: DataFrame with `[date, rvol_21d]`

**Validation**:
- [ ] RVol values in reasonable range (0.05 - 0.80)
- [ ] Spikes during known crisis periods (2020, 2011, 2015)

---

### Task 3.4: Add Contract Characteristics ✅ DONE
**Goal**: Include the selected contract's moneyness and time to maturity as features.

**Status**: ✅ **Implemented in `src/feature_engineer/contract_features.py`**. Uses `ContractFeatureExtractor` to extract moneyness, days to maturity, and IV from contract schedule.

**Input**:
- `contract_schedule` from Task 1.2

**Subtasks**:
- [x] Extract `moneyness` (K/S) for each rebalancing date
- [x] Extract `days_to_maturity` for each rebalancing date
- [x] Add `log_moneyness` for modeling
- [x] Add `impl_volatility` if available
- [x] Add `put_cost_pct` (mid_price / spot_price) if available

**Output**:
- `contract_features`: DataFrame with `[date, moneyness, log_moneyness, days_to_maturity, impl_volatility, ...]`

**Validation**:
- [x] Moneyness in range [0.85, 1.00]
- [x] Days to maturity in range [21, 60]

---

### Task 3.5: Assemble Full Feature Matrix ✅ DONE
**Goal**: Merge all features into a single training-ready DataFrame.

**Status**: ✅ **Implemented in `src/feature_engineer/feature_matrix.py`**. Uses `FeatureMatrixAssembler` to merge all features and target.

**Input**:
- `beta_features` from Task 3.1
- `vix_features` from Task 3.2
- `rvol_features` from Task 3.3
- `contract_features` from Task 3.4
- `target_df` from Task 2.4

**Subtasks**:
- [x] Merge all DataFrames on `date`
- [x] Define feature columns (X) and target column (y)
- [x] Check for and handle any missing values
- [x] Provide train/test split by date
- [x] Optional save to parquet

**Output**:
- `training_df`: Complete DataFrame ready for ML
- `assembler.get_feature_cols()`: List of selected features
- `assembler.get_X_y()`: Returns (X, y) numpy arrays

**Validation**:
- [x] ~180 rows (one per rebalancing date)
- [x] No missing values
- [x] All features have reasonable distributions (plot histograms)

---

## Phase 4: Model Training (Walk-Forward Validation)

### Task 4.1: Define Train/Test Splits ✅ DONE
**Goal**: Create the walk-forward validation schedule with monthly granularity.

**Status**: ✅ **Implemented in `src/model_training/walk_forward.py`**. Uses `WalkForwardValidator` with expanding window.

**Input**:
- `training_df` from Task 3.5

**Subtasks**:
- [x] Define initial training period: 2010-2017 (~96 samples = 8 years × 12 months)
- [x] Define test periods: 1 year each (2018, 2019, 2020, 2021, 2022, 2023, 2024)
- [x] Create split schedule:
  ```python
  splits = [
      {'train': ('2010-01-01', '2017-12-31'), 'test': ('2018-01-01', '2018-12-31')},
      {'train': ('2010-01-01', '2018-12-31'), 'test': ('2019-01-01', '2019-12-31')},
      # ... expanding window
  ]
  ```

**Output**:
- `walk_forward_splits`: List of train/test date ranges

**Validation**:
- [ ] Train periods never overlap with test periods
- [ ] Each test period comes strictly after its training period
- [ ] Each test period has 12 monthly predictions

---

### Task 4.2: Train XGBoost Model ✅ DONE
**Goal**: Train an XGBoost regressor with appropriate hyperparameters.

**Status**: ✅ **Implemented in `src/model_training/xgboost_trainer.py`**. Uses `XGBoostHedgeTrainer` with conservative hyperparameters.

**Input**:
- `training_df` with features and target
- `walk_forward_splits` from Task 4.1

**Subtasks**:
- [x] Define XGBoost hyperparameters (conservative for small dataset):
  ```python
  params = {
      'n_estimators': 100,
      'max_depth': 3,          # Shallow trees to prevent overfitting
      'learning_rate': 0.1,
      'reg_alpha': 1.0,        # L1 regularization
      'reg_lambda': 1.0,       # L2 regularization
      'min_child_weight': 5,   # Minimum samples per leaf
      'subsample': 0.8,
      'colsample_bytree': 0.8,
      'random_state': 42
  }
  ```
- [ ] For each split in walk-forward:
  - [ ] Extract train/test data
  - [ ] Fit model on training data
  - [ ] Predict on test data
  - [ ] Store predictions

**Output**:
- `predictions_df`: DataFrame with `[date, y_true, y_pred]` for all test periods

**Validation**:
- [ ] Predictions in valid range [0, 0.10]
- [ ] No data leakage (test dates strictly after training)

---

### Task 4.3: Evaluate Model Performance
**Goal**: Assess how well the model predicts optimal hedge weights.

**Input**:
- `predictions_df` from Task 4.2

**Subtasks**:
- [ ] Calculate regression metrics:
  - RMSE: Root Mean Squared Error
  - MAE: Mean Absolute Error
  - R²: Coefficient of determination
  ```python
  from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
  ```
- [ ] Calculate directional accuracy:
  ```python
  # Did model correctly predict "hedge more" vs "hedge less" than average?
  avg_w = y_true.mean()
  direction_correct = ((y_pred > avg_w) == (y_true > avg_w)).mean()
  ```
- [ ] Plot predicted vs actual scatter plot
- [ ] Plot feature importance

**Output**:
- Model performance metrics
- Feature importance ranking
- Diagnostic plots

**Validation**:
- [ ] R² > 0 (model better than predicting mean)
- [ ] Feature importances make intuitive sense (betas should be important)

---

## Phase 5: Backtesting Engine

### Task 5.1: Implement Portfolio Class ✅ DONE
**Goal**: Create a class that tracks portfolio state through rebalancing.

**Status**: ✅ **Implemented in `src/backtesting/portfolio.py`**. Uses `HedgedPortfolio` class.

**Input**:
- Initial portfolio value
- Cash management rules from specification

**Subtasks**:
- [ ] Define `HedgedPortfolio` class:
  ```python
  class HedgedPortfolio:
      def __init__(self, initial_value, initial_spy_price):
          self.cash = 0
          self.spy_value = initial_value
          self.put_value = 0
          self.n_spy = initial_value / initial_spy_price
          self.n_puts = 0
          self.MIN_EQUITY_WEIGHT = 0.95
          self.history = []
      
      def mark_to_market(self, spy_price, put_price):
          """Update values at current prices."""
          pass
      
      def rebalance(self, spy_price, old_put_price, new_put_price, target_hedge_weight):
          """Execute rebalancing with equity floor constraint."""
          pass
      
      def get_value(self, spy_price, put_price):
          """Return current total portfolio value."""
          pass
  ```
- [ ] Implement `mark_to_market` method
- [ ] Implement `rebalance` method with:
  - Liquidate old puts
  - Check equity floor
  - Cap hedge weight if needed
  - Sell SPY if insufficient cash
  - Buy new puts
- [ ] Implement `get_value` method
- [ ] Track history: `[date, total_value, spy_value, put_value, cash, hedge_weight]`

**Output**:
- `HedgedPortfolio` class

**Validation**:
- [ ] Portfolio value always positive
- [ ] Equity weight never drops below 93%
- [ ] Cash never negative

---

### Task 5.2: Implement Backtest Runner ✅ DONE
**Goal**: Run the full backtest for a given strategy with monthly rebalancing.

**Status**: ✅ **Implemented in `src/backtesting/runner.py`**. Uses `BacktestRunner` class.

**Input**:
- `HedgedPortfolio` class
- `price_paths` from Task 1.3
- `contract_schedule` from Task 1.2
- Hedge weights (model predictions or static)
- `rebalancing_dates` from Task 1.1 (first of each month)

**Subtasks**:
- [ ] Initialize portfolio at first rebalancing date (Jan 2010)
- [ ] Loop through each monthly rebalancing:
  ```python
  for i, rebal_date in enumerate(rebalancing_dates):
      # Get prices
      spy_price = get_spy_price(rebal_date)
      old_put_price = get_put_price(current_contract, rebal_date)
      new_put_price = get_put_price(new_contract, rebal_date)
      
      # Get hedge weight (from model or static)
      hedge_weight = get_hedge_weight(rebal_date, strategy)
      
      # Rebalance at beginning of month
      portfolio.rebalance(spy_price, old_put_price, new_put_price, hedge_weight)
      
      # Track daily values until next month's rebalancing
      for day in trading_days_until_next_month:
          daily_value = portfolio.get_value(spy_prices[day], put_prices[day])
          history.append(daily_value)
  ```
- [ ] Return full daily value history

**Output**:
- Function: `run_backtest(strategy, initial_value) → DataFrame[date, portfolio_value]`

**Validation**:
- [ ] Continuous daily values (no gaps)
- [ ] Values change smoothly (no sudden jumps except at monthly rebalancing)
- [ ] Rebalancing occurs exactly on first trading day of each month

---

### Task 5.3: Run All Three Strategies ✅ DONE
**Goal**: Execute backtests for Unhedged, Static Hedge, and Dynamic (XGBoost) strategies with monthly rebalancing.

**Status**: ✅ **Implemented via `run_strategy_comparison()` in `src/backtesting/runner.py`**.

**Input**:
- `run_backtest` function from Task 5.2
- Model predictions from Task 4.2

**Subtasks**:
- [ ] **Unhedged SPY** (Buy & Hold):
  ```python
  unhedged_values = run_backtest(strategy='unhedged', initial_value=1_000_000)
  ```
- [ ] **Static Hedge** (constant weight every month):
  - Calculate static weight: `w_static = training_target['w_opt'].mean()`
  ```python
  static_values = run_backtest(strategy='static', hedge_weight=w_static, initial_value=1_000_000)
  ```
- [ ] **Dynamic XGBoost** (predicted weight each month):
  ```python
  dynamic_values = run_backtest(strategy='dynamic', predictions=predictions_df, initial_value=1_000_000)
  ```

**Output**:
- Three DataFrames with daily portfolio values (2010-2024)

**Validation**:
- [ ] All three start with same initial value
- [ ] Unhedged should have highest volatility
- [ ] Dynamic should show adaptive behavior (higher hedge in 2020, lower in 2017)
- [ ] Monthly rebalancing visible in portfolio value series

---

## Phase 6: Performance Analysis and Visualization

### Task 6.1: Calculate Performance Metrics ✅ DONE
**Goal**: Compute all performance metrics for each strategy.

**Status**: ✅ **Implemented in `src/evaluation/metrics.py`**. Uses `compare_strategies()`.

**Input**:
- Daily portfolio values for all three strategies

**Subtasks**:
- [ ] Calculate for each strategy:
  ```python
  def calculate_metrics(values):
      returns = np.log(values[1:] / values[:-1])
      
      return {
          'total_return': (values[-1] / values[0]) - 1,
          'annualized_return': (values[-1] / values[0]) ** (252 / len(values)) - 1,
          'annualized_vol': returns.std() * np.sqrt(252),
          'sharpe_ratio': (returns.mean() * 252) / (returns.std() * np.sqrt(252)),
          'max_drawdown': calculate_max_drawdown(values),
          'win_rate': (returns > 0).mean()
      }
  ```
- [ ] Implement `calculate_max_drawdown`:
  ```python
  def calculate_max_drawdown(values):
      peak = np.maximum.accumulate(values)
      drawdown = (values - peak) / peak
      return drawdown.min()
  ```
- [ ] Create summary table

**Output**:
- `metrics_df`: DataFrame comparing all strategies

**Validation**:
- [ ] Metrics are reasonable (no impossible values)
- [ ] Sharpe ratios in typical range (-1 to +2)

---

### Task 6.2: Create Visualizations ✅ DONE
**Goal**: Generate plots for the final report.

**Status**: ✅ **Implemented in `src/evaluation/visualizations.py`**.

**Input**:
- Daily portfolio values
- Performance metrics
- Model predictions

**Subtasks**:
- [ ] **Plot 1: Cumulative Returns**
  - Three lines showing portfolio growth over time
  - Log scale on y-axis
  - Shade crisis periods (2020, 2022)

- [ ] **Plot 2: Drawdown Chart**
  - Show drawdowns for each strategy
  - Highlight max drawdown periods

- [ ] **Plot 3: Rolling Sharpe Ratio**
  - 1-year rolling Sharpe for each strategy
  - Shows consistency of performance

- [ ] **Plot 4: Hedge Weight Over Time**
  - Plot `w_opt` (actual optimal) vs `w_pred` (model predicted)
  - Overlay VIX for context

- [ ] **Plot 5: Feature Importance**
  - Bar chart of XGBoost feature importances
  - Shows which features drive predictions

- [ ] **Plot 6: Scatter: Predicted vs Actual Hedge Weight**
  - With R² annotation
  - 45-degree reference line

**Output**:
- All visualization functions
- Saved figures for report

---

### Task 6.3: Generate Summary Report ✅ DONE
**Goal**: Create a final summary of strategy performance.

**Status**: ✅ **Implemented via `create_full_report()` in `src/evaluation/visualizations.py`**.

**Input**:
- All metrics and visualizations

**Subtasks**:
- [ ] Create performance comparison table:
  ```
  | Metric              | Unhedged | Static | Dynamic (XGBoost) |
  |---------------------|----------|--------|-------------------|
  | Annualized Return   | X%       | X%     | X%                |
  | Annualized Vol      | X%       | X%     | X%                |
  | Sharpe Ratio        | X.XX     | X.XX   | X.XX              |
  | Max Drawdown        | -X%      | -X%    | -X%               |
  | Win Rate            | X%       | X%     | X%                |
  ```
- [ ] Calculate improvement metrics:
  - Sharpe improvement vs Unhedged
  - Drawdown reduction vs Unhedged
  - Sharpe improvement vs Static (value of dynamic sizing)
- [ ] Write key findings summary

**Output**:
- Final performance summary
- Key insights and conclusions

---

## Implementation Order Summary

```
Phase 1: Data Preparation
├── Task 1.1: Rebalancing dates ────────────────────────┐ OK
├── Task 1.2: Contract selection ───────────────────────┤
└── Task 1.3: Price series extraction ──────────────────┘
                                                        │
Phase 2: Target Calculation                             ▼
├── Task 2.1: Portfolio value calculator ───────────────┐
├── Task 2.2: Sharpe calculator ────────────────────────┤
├── Task 2.3: Optimizer ────────────────────────────────┤
└── Task 2.4: Calculate all targets ────────────────────┘
                                                        │
Phase 3: Feature Engineering                            ▼
├── Task 3.1: Beta features ────────────────────────────┐
├── Task 3.2: VIX features ─────────────────────────────┤
├── Task 3.3: RVol features ────────────────────────────┤
├── Task 3.4: Contract features ────────────────────────┤
└── Task 3.5: Assemble feature matrix ──────────────────┘
                                                        │
Phase 4: Model Training                                 ▼
├── Task 4.1: Define splits ────────────────────────────┐
├── Task 4.2: Train XGBoost ────────────────────────────┤
└── Task 4.3: Evaluate model ───────────────────────────┘
                                                        │
Phase 5: Backtesting                                    ▼
├── Task 5.1: Portfolio class ──────────────────────────┐
├── Task 5.2: Backtest runner ──────────────────────────┤
└── Task 5.3: Run all strategies ───────────────────────┘
                                                        │
Phase 6: Analysis                                       ▼
├── Task 6.1: Calculate metrics ────────────────────────┐
├── Task 6.2: Create visualizations ────────────────────┤
└── Task 6.3: Generate report ──────────────────────────┘
```

---

## Files to Create (Organized by Phase)

### Phase 1: Data Preparation (`src/data_preparation/`) ✅ COMPLETE
| File | Purpose | Status |
|------|---------|--------|
| `src/data_preparation/schedule.py` | Task 1.1 - Rebalancing date schedule | ✅ DONE |
| `src/data_preparation/contract_selector.py` | Task 1.2 - Contract selection logic | ✅ DONE |
| `src/data_preparation/price_extractor.py` | Task 1.3 - Price series extraction | ✅ DONE |

### Phase 2: Target Calculation (`src/target_calculation/`) ✅ COMPLETE
| File | Purpose | Status |
|------|---------|--------|
| `src/target_calculation/optimizer.py` | Tasks 2.1-2.4 - Ex-post optimization | ✅ DONE |

### Phase 3: Feature Engineering (`src/feature_engineer/`)
| File | Purpose | Status |
|------|---------|--------|
| `src/feature_engineer/beta_features.py` | Task 3.1 - Beta feature extraction | ✅ DONE |
| `src/feature_engineer/vix_features.py` | Task 3.2 - VIX features | ✅ DONE |
| `src/feature_engineer/rvol_features.py` | Task 3.3 - Realized volatility features | ✅ DONE |
| `src/feature_engineer/contract_features.py` | Task 3.4 - Contract characteristics | ✅ DONE |
| `src/feature_engineer/feature_matrix.py` | Task 3.5 - Full feature assembly | ✅ DONE |

**Note**: `src/features/realized.py` already exists with `RealizedVolCalculator` for daily RVol.

### Phase 4: Model Training (`src/models/`)
| File | Purpose | Status |
|------|---------|--------|
| `src/models/xgboost_hedger.py` | Tasks 4.1-4.3 - XGBoost training | ❌ TODO |

### Phase 5: Backtesting (`src/backtesting/`)
| File | Purpose | Status |
|------|---------|--------|
| `src/backtesting/portfolio.py` | Task 5.1 - Portfolio class | ❌ TODO |
| `src/backtesting/engine.py` | Tasks 5.2-5.3 - Backtest engine | ❌ TODO |

### Phase 6: Evaluation (`src/evaluation/`)
| File | Purpose | Status |
|------|---------|--------|
| `src/evaluation/metrics.py` | Task 6.1 - Performance metrics | ❌ TODO |
| `src/evaluation/visualizations.py` | Task 6.2 - Visualizations | ❌ TODO |

