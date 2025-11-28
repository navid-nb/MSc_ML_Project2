# 1 Dynamic Option Hedging Strategy with XGBoost Regression

This section details a quantitative strategy for determining the optimal dynamic hedge ratio for a large, fixed equity position (SPY) using a supervised machine learning approach.

## 1.1 Project Goal and Portfolio Definition

The core objective is to determine the **optimal hedge weight** ($w_{P,t}^*$) for put option contracts to purchase **at the beginning of each month**. This decision aims to maximize the portfolio's **Risk-Adjusted Return (RAR)** (Sharpe Ratio) over the subsequent monthly hedging period (~21 business days).

**Risk Management Philosophy:** The dynamic protective put strategy is itself a risk management mechanism. By construction, a protective put portfolio has bounded downside loss, capped at $(S_0 - K) + \text{Premium Paid}$. The XGBoost model learns to optimally size this protection based on market conditions.

- **Asset:** A large, fixed position of $N_S = 10^6$ units of the SPY ETF (tracking the S&P 500).

- **Rebalancing Frequency:** The hedge position is reset and re-evaluated **at the beginning of each calendar month** (first trading day of the month).

### Option Selection Criteria

To simplify the decision space, the put option contract used for hedging is strictly defined by the following rules:

1. **Maturity ($\tau$):** Select the contract with an expiry date **closest to, but greater than, 21 business days** from the rebalancing date. This ensures the put provides protection for approximately one month (until the next rebalancing).

2. **Strike Price ($K$):** Select the **Out-of-the-Money (OTM) put option** whose moneyness ($K/S$, where $S$ is the current SPY price) is **closest to 1** (i.e., closest to at-the-money while still being OTM).

Once the contract is selected, the only remaining decision variable is the hedge weight $w_P$, which serves as the target of our XGBoost model.

---

## 1.2 Choosing the Machine Learning Model

### Model Selection: XGBoost Regression

We choose **XGBoost (Extreme Gradient Boosting)** as the predictive model to determine the optimal hedge weight ($w_{P,t}^*$).

The rationale for selecting XGBoost over other models is as follows:

- **Non-Linearity and Complexity:** XGBoost provides the necessary non-linear modeling capacity to capture complex interactions between market features (volatility surface betas, VIX, Greeks) and the optimal hedge ratio, which simpler linear models cannot achieve.

- **Data Efficiency:** The use of extremely complex models like Neural Networks (NNs) or Deep Reinforcement Learning (DRL) requires generating vast amounts of simulated data (tens of thousands of paths, e.g., using JIVR or Heston models) for robust training. This is computationally expensive and complex to implement. XGBoost, however, is highly efficient and can be robustly trained on the thousands of data points derived directly from historical market data.

### Supervised Learning Framework

The problem is formulated as a **Supervised Regression** task. The model is trained to learn the mapping from observable market features (**X**) to a pre-calculated optimal historical action (**Y**), representing the ex-post optimal hedge weight for the upcoming month.

---

## 1.3 Creating the Training Dataset and Target Variable

The target variable, $w_{P,t}^*$ (the optimal hedge weight), must be calculated for every historical rebalancing date using a forward-looking, ex-post optimization process.

### A. The Target Variable: Hedge Weight

Instead of predicting the raw number of contracts $N_P$, we predict the **portfolio weight allocated to puts**:

$$w_P = \frac{N_P \times \text{Put Price}_t}{N_S \times \text{SPY Price}_t}$$

**Advantages of using weight instead of contract count:**
- **Scale-invariant:** Works across different price levels (2010 vs 2024)
- **Bounded:** Naturally falls within interpretable range (0% to ~10%)
- **Less noisy:** Ratios are more stable than absolute counts
- **Comparable:** Can directly compare hedge intensity across time

**At inference time**, convert weight back to contracts:
$$N_P = \frac{w_P^* \times N_S \times \text{SPY Price}_t}{\text{Put Price}_t}$$

### B. The Data Structure

The training data is a time-series dataframe where each row corresponds to a **monthly rebalancing date** (first trading day of each month).

**Table 1: Structure of the Supervised Training Dataset**

| Date | $\beta_1$ | $\beta_2$ | $\beta_3$ | $\beta_4$ | $\beta_5$ | VIX | Put Specs | $w_{P,t}^*$ |
|------|-----------|-----------|-----------|-----------|-----------|-----|-----------|-------------|
| 2010-01-04 | Value | Value | Value | Value | Value | Value | $K, \tau$ | Optimal Weight |
| 2010-02-01 | Value | Value | Value | Value | Value | Value | $K, \tau$ | Optimal Weight |
| 2010-03-01 | Value | Value | Value | Value | Value | Value | $K, \tau$ | Optimal Weight |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 2024-12-02 | Value | Value | Value | Value | Value | Value | $K, \tau$ | Optimal Weight |

- **Features (X):** Includes the volatility surface parameters ($\beta_1$ through $\beta_5$), market indicators (VIX), realized volatility measures, and the specific characteristics of the option contract chosen at time $t$ ($K/S$, $\tau$).

- **Target (Y):** The hedge weight $w_{P,t}^*$ that maximizes the Sharpe Ratio over the subsequent 21 business days.

### C. Objective Function and Ex-Post Optimization

The objective function to be maximized is the Sharpe Ratio, calculated from the daily log returns $R_p$.

$$\text{Sharpe}(w_P) = \frac{\text{Mean}(R_p) - R_f}{\text{StdDev}(R_p)}$$

Where $R_p$ is the series of daily log returns for the hedged portfolio over the monthly period.

**Step 1: The Helper Function (HF)** — The Helper Function calculates the Sharpe Ratio for a given hedge weight $w_P$ over the realized monthly period.

$$\text{HF}(\text{Start Date}, \text{End Date}, \text{Contract Specs}, w_P) \implies \text{Sharpe}$$

The daily portfolio value $V_{p,\tau}$ is calculated using the realized prices extracted from the options data source (OPPRCD):

$$V_{p,\tau} = (N_S \times \text{SPY Price}_\tau) + (N_P \times \text{Put Price}_\tau)$$

Where $N_P$ is derived from $w_P$ at the start of the period.

**Step 2: Finding the Optimal Hedge Weight $w_{P,t}^*$** — For each rebalancing date $t$, we perform the ex-post optimization:

$$w_{P,t}^* = \underset{w_P \in [0, w_{\max}]}{\text{argmax}} \left( \text{HF}(t, t+21, \text{Contract}_t, w_P) \right)$$

Where $w_{\max}$ is a reasonable upper bound (e.g., 10% of portfolio in puts).

A **numerical optimization algorithm** (e.g., `scipy.optimize.minimize_scalar`) should be used to efficiently find $w_{P,t}^*$.

---

## 1.4 Addressing the Training and Testing Strategy

### A. Monthly Rebalancing (Non-Overlapping Samples)

The model is trained on the **first trading day of each month**, ensuring non-overlapping monthly hedging periods.

```
January 2010:   [Jan 4 ────────────────── Jan 29]
February 2010:            [Feb 1 ────────────────── Feb 26]
March 2010:                         [Mar 1 ────────────────── Mar 31]
...
```

This ensures:
- No overlap between consecutive training samples
- Each sample represents an independent monthly hedging decision
- Aligns with standard calendar-based portfolio rebalancing
- Standard cross-validation techniques remain valid

**Expected sample size:** ~15 years × 12 months/year ≈ **180 training samples** (2010-2024)

### B. Time-Series Training and Retraining

To prevent look-ahead bias and ensure the model adapts to market regime shifts, a strict **Walk-Forward Validation** strategy with an **expanding training window** is employed.

1. **Initial Training:** Train the XGBoost model on an initial historical window (e.g., **2010 to 2017**).

2. **Testing Phase 1:** Test the fixed model on the subsequent out-of-sample period (e.g., **2017–2018**), using the model to make predictions every 21 business days.

3. **Retrain/Expansion:** Retrain the model on an **expanding training window** (e.g., **2010–2018**), incorporating the newly tested data.

4. **Testing Phase 2:** Test the new model on the next period (e.g., **2018–2019**).

5. **Iteration:** This process continues across the entire history.

---

## 1.5 Benchmarks and Performance Evaluation

The dynamic hedging strategy will be compared against two benchmarks:

### Benchmark 1: Unhedged SPY (Buy & Hold)

Pure equity exposure with no protective puts.

$$V_{t}^{\text{unhedged}} = N_S \times \text{SPY Price}_t$$

### Benchmark 2: Static Hedge

A constant hedge weight applied throughout the entire backtest period. The static weight is determined as the **average optimal weight** from the training period:

$$w_P^{\text{static}} = \frac{1}{T} \sum_{t=1}^{T} w_{P,t}^*$$

This represents a "naive" strategy that hedges with a fixed proportion regardless of market conditions.

### Performance Metrics

| Metric | Description |
|--------|-------------|
| **Annualized Return** | Geometric mean of returns, annualized |
| **Annualized Volatility** | Standard deviation of returns, annualized |
| **Sharpe Ratio** | Risk-adjusted return (primary metric) |
| **Maximum Drawdown** | Worst peak-to-trough decline |
| **Win Rate** | % of monthly periods with positive returns |
| **Hedge Cost** | Average premium spent as % of portfolio |

### Expected Outcome

The dynamic XGBoost strategy should outperform:
- **Unhedged SPY** during market stress (lower drawdowns, better risk-adjusted returns)
- **Static Hedge** by adapting hedge size to market conditions (reducing premium drag in calm markets, increasing protection when betas signal risk)

---

## 1.6 Feature Summary

| Feature | Description | Source |
|---------|-------------|--------|
| $\beta_1$ | IV Surface Level (Intercept) | Surface Model |
| $\beta_2$ | Slope Decay Factor | Surface Model |
| $\beta_3$ | Skew (Crash Fear) | Surface Model |
| $\beta_4$ | Smile (Tail Curvature) | Surface Model |
| $\beta_5$ | Smirk (OTM Put Demand) | Surface Model |
| VIX | Market Fear Index | CBOE |
| $\Delta$VIX | VIX Change (Momentum) | Calculated |
| RVol | Realized Volatility (21-day) | TAQ Data |
| $K/S$ | Put Moneyness | Contract Specs |
| $\tau$ | Days to Expiration | Contract Specs |

---

## 1.7 Cash Management and Portfolio Mechanics

### The Problem: Premium Drag

Protective puts have an inherent cost: **premium decay**. In bull markets (~70% of months), puts expire worthless or near-worthless. If we continuously sell SPY shares to fund puts, equity exposure could drift toward zero over time.

### Solution: Self-Financing with Equity Floor

We implement a **self-financing policy** with a **minimum equity allocation constraint** to prevent excessive drift while avoiding borrowing.

#### Portfolio Allocation Targets

| Component | Target Weight | Description |
|-----------|---------------|-------------|
| **SPY Equity** | $\geq 95\%$ | Minimum equity floor to prevent drift |
| **Put Hedge** | $w_P^*$ (model output) | Typically 1-5% based on market conditions |
| **Cash Buffer** | Residual | Small buffer for transaction smoothing |

$$w_{\text{SPY}} + w_{\text{Put}} + w_{\text{Cash}} = 100\%$$

#### Rebalancing Algorithm

At each rebalancing date $t$:

**Step 1: Mark to Market**
$$V_t = (N_{S,t-1} \times S_t) + (N_{P,t-1} \times P_t^{\text{old}}) + \text{Cash}_{t-1}$$

**Step 2: Liquidate Existing Puts**
- Sell old puts at current market value (may be $>0$ if ITM, or $\approx 0$ if deep OTM)
- Add proceeds to cash

**Step 3: Check Equity Weight**
$$w_{\text{SPY}}^{\text{current}} = \frac{N_{S,t-1} \times S_t}{V_t}$$

**Step 4: Determine Actual Hedge Weight**

If equity has drifted below the floor, cap the hedge to allow equity to rebuild:

$$w_P^{\text{actual}} = \begin{cases} 
w_P^{\text{model}} & \text{if } w_{\text{SPY}}^{\text{current}} \geq 0.95 \\
\min(w_P^{\text{model}}, w_{\text{SPY}}^{\text{current}} - 0.93) & \text{if } w_{\text{SPY}}^{\text{current}} < 0.95
\end{cases}$$

This ensures we never push equity below ~93% even when hedging.

**Step 5: Execute Trades**
1. Calculate put cost: $\text{Put Cost} = w_P^{\text{actual}} \times V_t$
2. If cash insufficient: Sell SPY shares to cover shortfall
3. Buy new puts with available funds

**Step 6: Update Holdings**
$$N_{P,t} = \frac{\text{Put Cost}}{P_t^{\text{new}}}$$
$$N_{S,t} = N_{S,t-1} - \frac{\max(0, \text{Put Cost} - \text{Cash})}{S_t}$$

### Why This Works

| Mechanism | Effect |
|-----------|--------|
| **Sharpe optimization** | Model learns low hedge weight in calm markets (reduces drag) |
| **Put residual value** | Rebalancing before expiry recovers time value |
| **Crash payoffs** | Put gains during downturns replenish the portfolio |
| **Equity floor (95%)** | Caps hedge if equity drifts, allowing natural rebuild |
| **Self-financing** | No borrowing, no compounding interest |

### Natural Safeguards Against Drift

1. **Adaptive Model**: XGBoost learns that heavy hedging in bull markets hurts Sharpe → outputs low $w_P^*$

2. **Mean Reversion**: After crashes, puts pay off → cash increases → can rebuild SPY position

3. **Bounded Premium Drag**: With average $w_P \approx 2\%$ and ~50% put value recovery at rebalancing, annual drag is manageable (~10-15%)

### Benchmark Consistency

All three portfolios use the **same rebalancing mechanics**:

| Portfolio | Hedge Weight | Rebalancing |
|-----------|--------------|-------------|
| **Unhedged SPY** | $w_P = 0$ | No rebalancing (buy & hold) |
| **Static Hedge** | $w_P = \bar{w}$ (constant) | Same algorithm, fixed weight |
| **Dynamic (XGBoost)** | $w_P = w_P^*$ (predicted) | Same algorithm, model weight |

This ensures **fair comparison** — any performance difference is due to hedge sizing, not mechanical differences.
