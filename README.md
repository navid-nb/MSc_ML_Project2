# ML in Finance — Deep Hedging: XGBoost-Driven Dynamic Put Hedge for SPY

End-to-end dynamic hedging strategy that uses XGBoost to learn the optimal put option allocation weight for an SPY equity portfolio. The target is the per-period hedge weight that maximizes ex-post Sharpe ratio, trained on IV surface features, realized volatility, and VIX signals. Benchmarked against unhedged and static-hedge portfolios over an out-of-sample period spanning COVID-19 (2020), the 2022 rate shock, and the 2024 bull run.

---

## Strategy Overview

Every month, we roll into a near-ATM OTM put on SPY (moneyness 0.90–1.00, 21–63 days to expiry). The size of the put position (hedge weight w ∈ [0%, 3%]) is determined by XGBoost trained on: volatility surface shape, realized volatility regime, VIX level and momentum, and contract characteristics. The model learns from historical periods where a higher hedge weight would have improved risk-adjusted returns.

---

## Pipeline & Methods

**1. Data Ingestion (WRDS + OptionMetrics)**
Pulled eight datasets covering SPY 2007–2024: CRSP daily prices, option price records (`opprcd`, 20M rows), implied volatility surface (`volsurf`), TAQ 1-minute intraday trades, CBOE VIX, zero-coupon yield curve, forward prices, option volume/OI. Applied liquidity filters, moneyness/maturity filters, and arbitrage constraints (butterfly and calendar spread).

**2. Contract Selection & Price Extraction**
Selected the optimal OTM put contract each month (closest to ATM within 0.90–1.00 moneyness and 21–63 day expiry). Extracted daily put and spot price paths for each rebalancing period. 215 contracts over 18 years with zero missing prices.

**3. Target Variable: Optimal Hedge Weight (w_opt)**
For each monthly holding period, computed the put allocation weight w* ∈ [0%, 3%] that maximized the ex-post Sharpe ratio of the hedged portfolio (SPY + w puts). This retrospective label serves as the training target for the XGBoost model.

**4. Realized Volatility from 5-Minute TAQ Data**
Computed realized variance using 5-minute subsampled returns from TAQ 1-minute intraday data for each of the 4,529 trading days (Realized Variance estimator). Annualized RVol averaged 12%.

**5. Implied Volatility Surface Calibration (Parametric ElasticNet)**
Fitted a parametric IV surface model daily to the full OptionMetrics volatility surface universe (5.4M rows after filters). Ran a grid-search tournament (284 candidates: parametric, polynomial, and spline models with varying regularization) to select the best model balancing RMSE and arbitrage-freeness (butterfly/calendar constraints). Extracted 5 surface betas per day:
- β₁ (Level/ATM volatility)
- β₂ (Slope decay)
- β₃ (Skew — put/call asymmetry)
- β₄ (Smile curvature)
- β₅ (Smirk/Tail behavior)

**6. Feature Matrix**
13 features assembled for 215 monthly observations: IV surface betas (β₁–β₅), log-VIX, VIX 21-day standard deviation, VIX z-score, log-realized volatility, log-RVol 21-day MA, RVol ratio (current vs. trailing), log-moneyness, days to maturity.

**7. XGBoost with Walk-Forward Validation**
Trained XGBoost regressor using rolling walk-forward validation (12-year training window, 1-year test windows, 6 splits: 2019–2024). No data leakage: each prediction uses only past data. Out-of-sample overall RMSE = 1.19%, directional accuracy = 70.4%.

Most important features (by XGBoost gain): log_rvol, log_moneyness, β₂, rvol_ratio, β₁.

**8. Backtesting — 3-Way Strategy Comparison (2019–2024, OOS)**
Ran three strategies with realistic mechanics (self-financing, monthly rollover, 0.65¢ commission per contract):

| Strategy | Total Return | Annualized Return | Sharpe | Max Drawdown |
|---|---|---|---|---|
| Unhedged (SPY) | +140.8% | +16.1% | 0.75 | −34.1% |
| Static Hedge (3% fixed) | +67.9% | +9.2% | 0.56 | −12.3% |
| **Dynamic XGBoost** | **+139.3%** | **+15.9%** | **0.80** | **−24.0%** |
| Oracle (perfect foresight) | +506.9% | +35.7% | 1.69 | −12.3% |

Dynamic hedging preserves near-unhedged returns (+139% vs +141%) while reducing max drawdown by 10 percentage points (−24% vs −34%) and improving Sharpe from 0.75 to 0.80. The large gap vs. the oracle upper bound shows significant room for improvement in hedge weight prediction.

---

## Key Files

| File | Description |
|------|-------------|
| [`main.ipynb`](main.ipynb) | Main notebook — full pipeline from data loading to backtest with all outputs |
| [`deep-hedging-final-report.pdf`](deep-hedging-final-report.pdf) | Full written report with methodology, results, and analysis |
| [`src/models/surface.py`](src/models/surface.py) | IV surface calibration tournament (parametric/polynomial/spline vs. ElasticNet/Ridge) |
| [`src/target_calculation/`](src/target_calculation/) | Optimal hedge weight calculation (maximize ex-post Sharpe) |
| [`src/features/realized.py`](src/features/realized.py) | Realized volatility from 5-min TAQ data |
| [`src/model_training/xgboost_trainer.py`](src/model_training/xgboost_trainer.py) | XGBoost training and walk-forward validation |
| [`src/backtesting/`](src/backtesting/) | Strategy simulation (unhedged, static, dynamic) with self-financing mechanics |
| [`src/evaluation/`](src/evaluation/) | Performance metrics, equity curves, drawdown, rolling Sharpe |
| [`docs/xgboost_hedging_strategy.md`](docs/xgboost_hedging_strategy.md) | Strategy design documentation |

**Data:** WRDS pull (OptionMetrics, CRSP, TAQ) stored as Parquet — last run included. WRDS credentials required to re-pull.

---

## Tools & Libraries

Python · XGBoost · scikit-learn · pandas · NumPy · Matplotlib · OptionMetrics (IV surface, option prices) · CRSP (daily prices) · TAQ (1-min intraday) · WRDS · yfinance (VIX)

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
jupyter notebook main.ipynb
```

On first run, `main.ipynb` detects no local data and pulls from WRDS (requires credentials). Subsequent runs reuse the last pulled dataset automatically. Python 3.10 recommended.
