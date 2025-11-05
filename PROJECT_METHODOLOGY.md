# ML-Driven Dynamic Hedging Strategy for Pension Fund Portfolio
## A Two-Stage Framework: Machine Learning Forecasting + Constrained Optimization

**Course:** MATH60610A - Machine Learning Applied to Financial Data  
**Project Type:** Term Project (20% of final grade)  
**Timeline:** 4 weeks  
**Team Size:** 3-4 people  
**Due Date:** December 3, 2025

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Research Question](#2-research-question)
3. [Narrative & Motivation](#3-narrative--motivation)
4. [Detailed Methodology](#4-detailed-methodology)
5. [Feature Engineering Plan](#5-feature-engineering-plan)
6. [Optimization Problem Formulation](#6-optimization-problem-formulation)
7. [Backtesting Framework](#7-backtesting-framework)
8. [Weekly Implementation Schedule](#8-weekly-implementation-schedule)
9. [Evaluation Metrics & Benchmarks](#9-evaluation-metrics--benchmarks)
10. [Expected Deliverables](#10-expected-deliverables)

---

## 📋 Project Implementation Priority

**🎯 CORE PROJECT (Week 1-3) - Guaranteed Deliverable:**
- ✅ **Model A:** Volatility Forecaster (XGBoost) - Predicts 30-day realized volatility
- ✅ **Model C:** Tail Risk Classifier (Random Forest) - Flags high-risk periods
- ✅ **19 Features:** All 5 fitted β factors (parametric IV model) + RV/BV decomposition + microstructure + market context
- ✅ **Optimization:** Rule-based or simple cvxpy combining both models
- ✅ **Backtesting:** Walk-forward validation with transaction costs (2010-2024)

**⭐ ENHANCEMENT (Week 3-4) - If Time Permits:**
- ⭐ **Model B:** Uncertainty Quantification (quantile regression) - Adds confidence intervals
- ⭐ **Model D:** Volatility Risk Premium forecasting (Lasso) - Cost optimization layer

---

## 1. Executive Summary

This project develops a **two-stage framework** combining machine learning volatility forecasting with constrained portfolio optimization to improve risk-adjusted returns for a pension fund mandate. The system leverages implied volatility surface dynamics, option market microstructure features, and external market indicators to dynamically select optimal hedging strategies while respecting real-world institutional constraints.

**Theoretical Motivation:** 

Our approach is inspired by the **JIVR (Joint dynamics of returns and Implied Volatility surface)** framework (François et al., 2024, B2_Implied_Volatility), which jointly models:
1. Underlying asset returns
2. The five factors of the implied volatility surface ($\beta_1, \ldots, \beta_5$)
3. Their interdependencies via correlated innovations

However, rather than specifying parametric dynamics for the IV surface factors (as in JIVR's VAR-NGARCH specification), we adopt a **more flexible ML-based approach** that:
- **Extracts the same 5 IV surface factors (β₁-β₅) daily** via the parametric model from B2_Implied_Volatility §3
- Uses these fitted β factors as ML features (not state variables requiring dynamic specifications)
- Captures non-linear relationships via gradient boosting (not linear VAR)
- Incorporates additional market microstructure signals beyond IV surface
- Directly optimizes hedging decisions (not just forecasting distributions)

**Key Innovation:** Rather than simply predicting volatility and buying protection, our framework **dynamically optimizes equity exposure alongside hedge characteristics** (strike selection, maturity, notional size). When ML predicts high tail risk, the optimizer endogenously chooses to reduce equity weight—not to buy bonds, but to **free capital for more effective put options**. This creates tail-risk-contingent leverage of protection under realistic constraints (maximum drawdown, hedging budget).

---

## 2. Research Question

### Primary Research Question

> **"Can a two-stage framework that combines machine learning volatility forecasts—leveraging implied volatility surface decomposition (term structure, skew, smirk) and option market microstructure signals—with constrained portfolio optimization improve the risk-adjusted returns of an S&P 500-based pension fund portfolio by dynamically selecting optimal protective put strategies (strike, maturity, hedge ratio) while respecting institutional constraints on maximum drawdown (≤15%), annual hedging budget (≤2%), and tail risk limits (95% VaR ≤ -8%)?"**

### Decomposed Sub-Questions

1. **Prediction Accuracy:** Can ML models trained on IV surface features and microstructure signals predict 30-day forward realized volatility spikes (>20% annualized) with acceptable precision (>70%) and recall (>60%)?

2. **Feature Importance:** Which features contribute most to prediction accuracy: long-term IV level, term structure slope, put skew, call skew, or microstructure signals (put-call ratios, bid-ask spreads)?

3. **Optimization Value-Add:** Does constrained optimization of hedge characteristics (strike, maturity, notional) improve risk-adjusted returns compared to naive hedging rules (e.g., "buy 25Δ puts when VIX > 25")?

4. **Cost Effectiveness:** Can dynamic ML-guided hedging reduce total hedging costs while maintaining or improving downside protection compared to static hedging strategies?

5. **Crisis Performance:** How does the strategy perform during actual market stress periods (2011 European debt crisis, 2015 China market turmoil, 2018 VIX spike, 2020 COVID crash, 2022 inflation/rate shock)?

---

## 2.1 Critical Methodological Note: Train/Test Split

### ⚠️ **MOST IMPORTANT RULE: Avoid Data Snooping Bias**

This project follows **strict train/test separation** to ensure academic rigor and avoid overfitting:

#### **Training Period: 2010-2020 (11 years)**
- **Purpose:** Model development, feature engineering, hyperparameter tuning
- **What you CAN do:**
  - Try different features
  - Tune hyperparameters using cross-validation
  - Experiment with different ML algorithms
  - Iterate on optimization constraints
  - Look at data, plot charts, explore patterns
- **Cross-Validation:** Use 5-fold walk-forward CV **within this period**
- **Final Step:** Train models on full training period with best hyperparameters

#### **Test Period: 2021-2024 (4 years)**
- **Purpose:** True out-of-sample evaluation
- **What you CANNOT do:**
  - Change hyperparameters based on test results
  - Add/remove features after seeing test performance
  - Adjust optimization constraints to improve test metrics
  - Re-run experiments multiple times until test results look good
- **What you CAN do:**
  - Retrain models monthly with expanding window (but same hyperparameters)
  - Execute strategy and measure performance
  - Compare to benchmarks (also evaluated on same test period)

#### **What to Report in Your Paper:**

```
CORRECT FORMAT:
"We trained our models on 2010-2020 data using 5-fold walk-forward cross-validation 
for hyperparameter tuning. All hyperparameters were locked before evaluating on the 
test period (2021-2024). The results reported below are from the test period only, 
representing true out-of-sample performance."

```

#### **How to Handle if Test Results Are Poor:**

If your test period performance is disappointing:
- ✅ **GOOD:** Discuss why in limitations section (e.g., "2022 inflation regime was unprecedented")
- ✅ **GOOD:** Suggest improvements for future work
- ✅ **GOOD:** Report honestly what worked and what didn't
- ❌ **BAD:** Go back and change hyperparameters to make test results better
- ❌ **BAD:** Add new features that you "discover" by looking at test period failures
- ❌ **BAD:** Cherry-pick different test period dates

---

## 3. Narrative & Motivation

### Business Context

**We are a pension fund** managing a diversified portfolio of U.S. equities, benchmarked to the S&P 500. Our mandate requires:
- Delivering competitive long-term returns for beneficiaries
- Maintaining capital preservation during market stress
- Operating within strict risk management guidelines
- Justifying all hedging costs to stakeholders

### The Problem

Periods of high volatility create significant challenges:
- **Tail Risk Exposure:** Large drawdowns erode capital and create funding shortfalls
- **Recovery Time:** Deep losses require years of outperformance to recover
- **Beneficiary Confidence:** Retirees depend on stable returns; volatility creates anxiety

### Current Approaches & Their Limitations

| Strategy | Approach | Limitation |
|----------|----------|------------|
| **No Hedging** | Stay 100% long equities | Fully exposed to crashes; 40-50% drawdowns possible |
| **Static Hedging** | Always hold protective puts | Expensive; erodes returns in calm markets (~2%/year drag) |
| **Naive Rules** | "Buy puts when VIX > 25" | Late signal; often buy after spike; overpay |
| **Manual Discretion** | Portfolio manager judgment | Inconsistent; behavioral biases; not scalable |

### Our Proposed Solution

A **systematic, data-driven framework** that:
1. **Predicts** volatility regimes using ML trained on option market signals
2. **Quantifies** tail event probabilities (not just average volatility)
3. **Optimizes** hedge selection AND equity exposure under real institutional constraints
4. **Dynamically reduces equity** (85-100%) when tail risk is high, freeing capital for better put protection
5. **Adapts** as market conditions evolve
6. **Documents** all decisions for stakeholder transparency

**Key Insight:** Rather than static asset allocation, our framework **endogenously determines optimal equity reduction** to afford institutional-grade tail protection when ML models signal elevated risk.

### Why This Matters (Stakeholder Value)

- **For Beneficiaries:** Better risk-adjusted returns; smoother wealth accumulation
- **For Fund Managers:** Systematic process reduces stress; defensible decisions
- **For Regulators:** Transparent, documented risk management framework
- **For Academic Community:** Novel integration of ML + optimization in practical setting

---

## 4. Detailed Methodology

### 4.0 Theoretical Foundation

Our methodology builds on three key theoretical frameworks from the course:

**1. Implied Volatility Surface Decomposition (B2_Implied_Volatility)**

We adopt the **5-factor parametric IV surface model** (François et al., 2022):

$$\sigma(M, \tau) = \beta_1 + \beta_2 \exp(-\sqrt{\tau/T_{conv}}) + \beta_3 f_{money}(M) + \beta_4 (1-\exp(-M^2))\log(\tau/T_{max}) + \beta_5 (1-\exp(3M))^3\log(\tau/T_{max})\mathbb{1}_{\{M<0\}}$$

These factors represent:
- $\beta_1$: Long-term ATM IV level
- $\beta_2$: Term structure slope
- $\beta_3$: Moneyness slope (put-call skew)
- $\beta_4$: Smile attenuation
- $\beta_5$: Smirk (downside fear premium)

This decomposition provides a **model-free representation** of the entire options market information, avoiding the need to specify complex underlying dynamics.

**2. Realized Volatility Decomposition (B2_Aspects_of_Volatility)**

Following Barndorff-Nielsen and Shephard (2004, 2006), we decompose total price variability into:

$$QV_{t,t+\tau} = \underbrace{\int_t^{t+\tau} V_s \, ds}_{\text{Continuous (RV)}} + \underbrace{\sum_{i=N_t}^{N_{t+\tau}} Y_i^2}_{\text{Jump component}}$$

where:
- **Realized Variance (RV)**: $\sum_{i=1}^n R_{t+i\tau/n}^2$ captures total variation
- **Bipower Variation (BV)**: $\frac{\pi}{2}\sum_{i=2}^n |R_{t+i\tau/n}||R_{t+(i-1)\tau/n}|$ isolates continuous component
- **Jump contribution**: $\max(RV - BV, 0)$ estimates discrete jumps

This allows us to separately model **diffusive risk** (continuous volatility) and **tail risk** (jumps).

**3. Risk Measure Theory (B1_Market_Modeling)**

Our optimization uses **Conditional Value-at-Risk (CVaR)** as the tail risk measure:

$$\text{CVaR}_{\alpha}(L) = \mathbb{E}[L \,|\, L \geq \text{VaR}_{\alpha}(L)]$$

CVaR is a **coherent risk measure** (satisfies monotonicity, translation invariance, positive homogeneity, and subadditivity), making it theoretically superior to VaR for portfolio optimization.

---

Our framework consists of **two interconnected stages**: ML prediction models that generate forecasts with uncertainty estimates, feeding into a constrained optimization engine that makes actionable portfolio decisions.

### Stage 1: Machine Learning Prediction Models

**Implementation Priority:**

We implement **two core ML models** (A & C) as the foundation, with **two optional enhancement models** (B & D) to be added if time permits:

- **CORE Models (Essential):** Models A & C provide the fundamental volatility forecasting and tail risk detection
- **ENHANCEMENT Models (Optional):** Models B & D add uncertainty quantification and cost optimization

This prioritization ensures a complete, working project within the 4-week timeline while allowing for sophistication if resources allow.

---

#### Model A: Realized Volatility Forecaster 🎯 **[CORE - PRIORITY 1]**

**Objective:** Predict 30-day forward realized volatility of S&P 500

**Target Variable:**
```python
# Calculate realized volatility over next 30 trading days
σ_realized(t, t+30) = sqrt(252) * std(log_returns[t+1 : t+30])
```

**Model Type:** Gradient Boosting Regression (XGBoost)

**Training Details:**
- Loss function: Mean Squared Error (MSE)
- Cross-validation: Walk-forward (5 folds, expanding window)
- Hyperparameters to tune: max_depth, learning_rate, n_estimators, subsample
- Feature importance: SHAP values for interpretability

**Why This Model is CORE:**
- **Essential:** Point estimate of expected volatility drives all hedging decisions
- **Foundation:** All other models and optimization depend on this forecast
- **Course Connection:** Directly applies quadratic variation theory from B2_Aspects_of_Volatility
- **Regression:** Allows continuous volatility predictions (not just binary high/low)
- **XGBoost:** Handles non-linear relationships between IV surface and realized vol

---

#### Model B: Volatility Forecast Uncertainty ⭐ **[OPTIONAL ENHANCEMENT]**

**Status:** Implement **only if Models A & C are complete and time permits** (Week 3-4).

**Objective:** Quantify uncertainty around volatility forecast (prediction intervals)

**Target Variables:**
```python
# Predict 10th, 50th, 90th percentiles of realized vol distribution
σ_10th_percentile = quantile(σ_realized, 0.10)
σ_50th_percentile = quantile(σ_realized, 0.50)  # Median
σ_90th_percentile = quantile(σ_realized, 0.90)
```

**Model Type:** Quantile Gradient Boosting (requires 3 separate models, one per quantile)

**Why This is an Enhancement (not essential):**
- **Value-Add:** Provides confidence intervals for more nuanced hedging decisions
- **Course Connection:** Relates to risk measure uncertainty from B1_Market_Modeling
- **Complexity:** Requires training 3 models instead of 1
- **Fallback:** Can use rolling standard deviation of Model A predictions instead

**Simple Alternative (if time constrained):**
```python
# Instead of full quantile regression:
uncertainty = predictions.rolling(20).std()  # Simple, works well enough
```

**Connection to Optimization (if implemented):**
```
High Uncertainty (wide bands) → Optimizer increases hedge ratio
Low Uncertainty (narrow bands) → Optimizer can take more risk
```

---

#### Model C: Tail Risk Classifier 🎯 **[CORE - PRIORITY 2]**

**Objective:** Predict whether next 30 days will contain a severe tail event

**Target Variable:**
```python
# Binary label for tail risk event
tail_event = 1 if any of:
    - 30-day realized vol > 25% annualized
    - Maximum 1-day return < -3%
    - Maximum 5-day drawdown > 7%
else tail_event = 0
```

**Model Type:** Random Forest Classifier (interpretable, handles imbalanced data)

**Training Details:**
- Class imbalance: Tail events ~15-20% of data
- Address with: SMOTE oversampling or class weights
- Probability calibration: Platt scaling or isotonic regression
- Threshold tuning: Optimize F1 or precision-recall trade-off

**Why This Model is CORE:**
- **Risk Management Requirement:** Project explicitly requires tail risk component
- **Clear Decision Trigger:** P(tail event) > threshold → activate protection
- **Strong Course Connection:** Combines CVaR (B1_Market_Modeling) + Jump Detection (B2_Aspects_of_Volatility)
- **Interpretable:** Feature importance shows what predicts crises
- **Complements Model A:** Provides binary signal while Model A gives continuous forecast
- **Classification Task:** Shows versatility (regression + classification)

**Decision Rule in Optimization:**
```python
if P(tail_event) > 0.70:  # High confidence
    → Activate full protection (buy puts)
elif P(tail_event) > 0.40:  # Moderate signal
    → Partial hedge (collar or small put position)
else:
    → No hedge (stay fully invested)
```

---

#### Model D: Volatility Risk Premium Forecaster ⭐ **[OPTIONAL ENHANCEMENT]**

**Status:** Implement **only if Models A & C are complete and time permits** (Week 3-4).

**Objective:** Identify when implied volatility is cheap/expensive relative to predicted realized vol

**Target Variable:**
```python
# Volatility risk premium (what market charges vs actual risk)
vol_risk_premium = IV_ATM_30d - σ_realized_30d_forward

# Positive VRP → IV overprices risk (options expensive)
# Negative VRP → IV underprices risk (options cheap)
```

**Model Type:** Linear Regression with Lasso regularization (sparse feature selection)

**Why This is an Enhancement (not essential):**
- **Value-Add:** Adds cost optimization to hedging decisions (addresses transaction costs requirement)
- **Strong Course Connection:** Directly applies IV vs RV spread from B2_Implied_Volatility (risk-neutral Q vs physical P)
- **Simple to Implement:** Linear regression with Lasso (faster than XGBoost/RF)
- **Fallback:** Can observe current VRP directly without forecasting

**Simple Alternative (if time constrained):**
```python
# Instead of forecasting VRP:
current_vrp = iv_atm_30d - realized_vol_30d  # Observe directly
if current_vrp > 5%:  # Options expensive
    cost_adjustment = 0.7  # Reduce hedging
else:
    cost_adjustment = 1.0  # Normal hedging
```

**Connection to Optimization (if implemented):**
```
High predicted VRP → Optimizer reduces hedge size (options expensive)
Low/negative VRP → Optimizer increases hedge size (options cheap)
```

---

#### Implementation Strategy Summary

**Minimum Viable Project (Guaranteed Complete):**
- ✅ Model A: Volatility Forecaster (XGBoost regression)
- ✅ Model C: Tail Risk Classifier (Random Forest)
- ✅ 19 engineered features (all 5 IV surface factors + RV/BV decomposition)
- ✅ Rule-based optimization combining both models
- ✅ Walk-forward backtesting with transaction costs
- ✅ Complete in 3 weeks with 1 week buffer for report/polish

**Enhanced Version (If Time Permits):**
- ⭐ Model B: Add uncertainty quantification (Week 3-4)
- ⭐ Model D: Add VRP forecasting for cost optimization (Week 3-4)
- ⭐ More sophisticated cvxpy optimization with constraints

**Timeline:** Prioritize Models A & C in Week 2. Only proceed to Models B & D if Week 2 goes smoothly.

---

#### Model Architecture Considerations

**Why XGBoost/Random Forest instead of Neural Networks?**

While **feed-forward neural networks** (B3_NNets) are universal approximators and could potentially capture complex non-linear relationships, we choose tree-based models for several practical reasons:

1. **Tabular data performance:** Tree-based models (XGBoost, Random Forest) empirically outperform neural networks on tabular data (Shwartz-Ziv & Armon, 2022)

2. **Feature interpretability:** SHAP values from tree models provide clear feature importance, crucial for stakeholder communication and risk management

3. **Training efficiency:** No hyperparameter-sensitive initialization; less prone to local minima (unlike backpropagation with stochastic gradient descent)

4. **Robustness:** Trees handle missing values and outliers naturally; no need for extensive feature scaling

5. **Sample size:** With ~48 months in test period, deep neural networks risk overfitting despite having more parameters

**Neural Network Alternative (If Time Permits):**

If computational resources and time allow, a **feed-forward neural network** with:
- Architecture: Input (22) → Hidden (64, ReLU) → Hidden (32, ReLU) → Output
- Regularization: Dropout (0.3) + L2 weight decay
- Training: Stochastic gradient descent with adaptive learning rate (Adam optimizer)
- Early stopping on validation set

However, this should be considered an **optional enhancement**, not a requirement, given the 4-week timeline.

---

### Stage 2: Constrained Portfolio Optimization

The optimization engine receives ML forecasts as inputs and solves for optimal portfolio allocation and hedge characteristics **monthly** (rebalancing frequency).

#### Decision Variables (What We Optimize)

```python
# Portfolio allocation
w_equity = Variable()  # Weight in SPX (0.85 to 1.00)
# Implicit: w_cash = 1 - w_equity (earns risk-free rate)

# Put option characteristics
put_strike_delta = Variable(integer=True)  # Discrete: {0, 5, 10, 25, 50}
put_maturity_days = Variable(integer=True) # Discrete: {30, 60, 90}
put_notional_pct = Variable()              # Continuous: [0, 1] (% of equity to hedge)

# Continuous relaxation for computational tractability:
# Initially solve with continuous variables, then round to discrete
```

**Key Insight:** When ML predicts high tail risk, optimizer may reduce equity to 85%, with freed 15% cash used to fund better (more expensive) put protection.

#### Objective Function (What We Maximize)

We use a **risk-adjusted return metric** combining expected return, variance, and tail risk:

```
Maximize: μ_p - λ_var * σ²_p - λ_tail * CVaR_95%

Where:
μ_p      = Expected portfolio return (from ML Model A)
σ²_p     = Portfolio variance (from Model A + Model B uncertainty)
CVaR_95% = Conditional Value at Risk at 95% (expected loss beyond VaR)
λ_var    = Risk aversion parameter (tune: 0.5 to 2.0)
λ_tail   = Tail risk aversion (tune: 1.0 to 5.0)
```

**Components Calculation:**

```python
# Expected portfolio return (1 month horizon)
μ_p = w_equity * r_equity_forecast +
      (1 - w_equity) * r_f -  # Cash portion earns risk-free rate
      hedge_cost

# Hedge cost calculation
hedge_cost = put_notional_pct * put_premium * (12/put_maturity_months)

# Portfolio variance (incorporating forecast uncertainty)
σ²_p = w_equity² * (σ²_equity_forecast + uncertainty_penalty)
# Note: Cash has zero variance

# Tail risk (CVaR) - approximated from ML Model C tail probability
CVaR_95% ≈ -w_equity * S₀ * P(tail_event) * expected_tail_loss
```

---

#### Constraints (Institutional Requirements)

**1. Equity Weight Constraints**
```python
# Basic allocation bounds
0.85 ≤ w_equity ≤ 1.00       # Can reduce equity up to 15% to fund hedges
# Implicit: w_cash = 1 - w_equity (remainder held in cash)
```

**Interpretation:** Full equity exposure during calm periods (100%). During predicted crises, optimizer may reduce to 85% equity, using freed 15% cash to purchase better (higher delta, longer maturity) put protection.

**2. Maximum Drawdown Constraint (Critical)**
```python
# Maximum peak-to-trough loss
Max_Drawdown ≤ 15%

# Implementation (approximate, based on historical simulation):
worst_case_portfolio_return = (
    w_equity * worst_case_equity_return +
    put_notional_pct * put_payoff_in_crisis
)
require: worst_case_portfolio_return ≥ -0.15
```

**3. Annual Hedging Budget Constraint**
```python
# Total cost of all put options over 1 year
annual_hedge_cost = Σ(monthly_put_premiums) ≤ 2% of portfolio value

# For monthly rebalancing:
monthly_hedge_cost ≤ 0.02 / 12 = 0.0017 (0.17% per month)
```

**4. Tail Risk Limit (VaR Constraint)**
```python
# 95% Value-at-Risk must not exceed 8%
VaR_95% ≤ 8%

# Calculated from portfolio distribution (ML Model C provides tail prob)
P(portfolio_return < -0.08) ≤ 0.05
```

**5. Put Option Availability Constraints**
```python
# Can only buy puts with liquid strikes/maturities
put_strike_delta ∈ {0, 5, 10, 25, 50}  # Discrete deltas (0 = no hedge)
put_maturity_days ∈ {30, 60, 90}       # Standard maturities
put_notional_pct ≥ 0                   # No short options (no selling premium)
```

**6. Turnover / Transaction Cost Constraint**
```python
# Limit portfolio rebalancing frequency
Σ|w_today - w_last_month| ≤ 0.30  # Max 30% turnover per month

# This prevents excessive trading costs
```

---

#### Optimization Solution Method

**Primary Approach: Sequential Convex Programming**

The problem has both continuous (weights, notional) and discrete (strike, maturity) variables, making it a **Mixed-Integer Quadratic Program (MIQP)**.

**Step 1: Continuous Relaxation**
```python
import cvxpy as cp

# Relax discrete variables to continuous
put_strike_delta_relaxed = cp.Variable()  # [0, 50]
put_maturity_relaxed = cp.Variable()      # [30, 90]

# Solve convex problem
problem = cp.Problem(objective, constraints)
problem.solve(solver=cp.GUROBI)  # or ECOS, SCS

optimal_strike_continuous = put_strike_delta_relaxed.value
optimal_maturity_continuous = put_maturity_relaxed.value
```

**Step 2: Rounding to Feasible Solution**
```python
# Round to nearest discrete value
discrete_strikes = [0, 5, 10, 25, 50]
optimal_strike = min(discrete_strikes, 
                     key=lambda x: abs(x - optimal_strike_continuous))

discrete_maturities = [30, 60, 90]
optimal_maturity = min(discrete_maturities,
                       key=lambda x: abs(x - optimal_maturity_continuous))
```

**Step 3: Verification**
```python
# Verify rounded solution satisfies all constraints
# If not, solve grid search over discrete variables
```

**Alternative: Grid Search (Fallback)**

If convex relaxation doesn't work well:
```python
# Brute force over discrete grid (5 strikes × 3 maturities = 15 combinations)
best_objective = -inf
for strike in [0, 5, 10, 25, 50]:
    for maturity in [30, 60, 90]:
        # Solve for continuous variables (weights, notional) given fixed strike/maturity
        obj_value = solve_continuous_subproblem(strike, maturity)
        if obj_value > best_objective:
            best_objective = obj_value
            best_strike = strike
            best_maturity = maturity
```

---

## 5. Feature Engineering Plan

We engineer **18 features** from OptionMetrics data, organized into 4 categories:

### Category A: Implied Volatility Surface Factors (5 features)

**⭐ Core Course Connection:** These features are the **5 fitted parameters (β₁, β₂, β₃, β₄, β₅)** from the parametric IV surface model in **B2_Implied_Volatility (Section 3)** by François et al. (2022).

Rather than using observable IV characteristics, we fit the full parametric model **daily** to extract the latent factors that govern the entire surface shape.

| # | Feature Name | Parameter | Description | Course Reference |
|---|--------------|-----------|-------------|------------------|
| **F1** | `beta_1_level` | β₁ | Long-term ATM implied volatility level | B2_Implied_Volatility §3.2 |
| **F2** | `beta_2_term_slope` | β₂ | Time-to-maturity slope (exponential decay) | B2_Implied_Volatility §3.2 |
| **F3** | `beta_3_money_slope` | β₃ | Moneyness slope (linear for puts, tanh for calls) | B2_Implied_Volatility §3.2 |
| **F4** | `beta_4_smile_atten` | β₄ | Smile attenuation (how smile changes with maturity) | B2_Implied_Volatility §3.2 |
| **F5** | `beta_5_smirk` | β₅ | Smirk (asymmetry for OTM calls) | B2_Implied_Volatility §3.2 |

---

**Parametric Model Specification (from B2_Implied_Volatility §3.1):**

$$\begin{align}
\sigma(M, \tau) &= \beta_1 + \beta_2 \exp\left(-\sqrt{\tau/T_{conv}}\right) \\
&\quad + \beta_3\left(M\mathbb{1}_{\{M\geq0\}} + \frac{e^{2M} - 1}{e^{2M} + 1}\mathbb{1}_{\{M<0\}}\right) \\
&\quad + \beta_4\left(1 - \exp(-M^2)\right)\log(\tau/T_{max}) \\
&\quad + \beta_5\left(1 - \exp(3M)\right)^3\log(\tau/T_{max})\mathbb{1}_{\{M<0\}}
\end{align}$$

Where:
- **M**: Moneyness = $\frac{1}{\sqrt{\tau}}\log\left(\frac{F_{t,\tau}}{K}\right)$
- **τ**: Time to maturity (in years)
- **T_conv** = 0.25 years: fast convexity change location
- **T_max** = 5 years: maximum maturity scale

---

**Implementation (Daily β Factor Estimation):**

```python
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

def fit_iv_surface_daily(df_volsurf, date, prev_betas=None):
    """
    Fit the 5-factor parametric IV surface model for a single day.
    
    Implements Bayesian-Regularized OLS (OLS++) from B2_Implied_Volatility §3.3.
    
    Parameters:
    -----------
    df_volsurf : DataFrame
        Volatility surface data with columns: date, days, delta, impl_volatility, 
        cp_flag, impl_strike, forward_price
    date : datetime
        Date to fit the model
    prev_betas : array, optional
        Previous day's β estimates for priors (β₃, β₅)
    
    Returns:
    --------
    beta_hat : array of shape (5,)
        Fitted parameters [β₁, β₂, β₃, β₄, β₅]
    """
    # Constants from the model
    T_conv = 0.25  # 3 months
    T_max = 5.0    # 5 years
    
    # Filter data for this date
    data = df_volsurf[df_volsurf['date'] == date].copy()
    
    if len(data) < 50:  # Need sufficient data points
        return None
    
    # Calculate moneyness M = (1/√τ) * log(F/K)
    data['tau'] = data['days'] / 365.0
    data['moneyness'] = (1.0 / np.sqrt(data['tau'])) * np.log(
        data['forward_price'] / data['impl_strike']
    )
    
    # Define factor functions (from B2_Implied_Volatility Eq. 3.1)
    def f1(M, tau):
        """Factor 1: Constant (level)"""
        return np.ones_like(M)
    
    def f2(M, tau):
        """Factor 2: Term structure slope"""
        return np.exp(-np.sqrt(tau / T_conv))
    
    def f3(M, tau):
        """Factor 3: Moneyness slope"""
        # Linear for puts (M ≥ 0), tanh for calls (M < 0)
        result = np.where(
            M >= 0,
            M,  # Puts: linear
            (np.exp(2*M) - 1) / (np.exp(2*M) + 1)  # Calls: tanh-like
        )
        return result
    
    def f4(M, tau):
        """Factor 4: Smile attenuation"""
        return (1 - np.exp(-M**2)) * np.log(tau / T_max)
    
    def f5(M, tau):
        """Factor 5: Smirk (only for M < 0)"""
        return ((1 - np.exp(3*M))**3) * np.log(tau / T_max) * (M < 0).astype(float)
    
    # Construct design matrix X (N_obs × 5)
    M = data['moneyness'].values
    tau = data['tau'].values
    
    X = np.column_stack([
        f1(M, tau),
        f2(M, tau),
        f3(M, tau),
        f4(M, tau),
        f5(M, tau)
    ])
    
    # Observed implied volatilities
    Y = data['impl_volatility'].values
    
    # ========================================
    # Bayesian Priors (from B2_Implied_Volatility §3.3)
    # ========================================
    
    # Prior for β₁: 1-year ATM IV
    mask_1y_atm = (data['tau'].between(0.9, 1.1)) & (data['moneyness'].abs() < 0.05)
    beta_1_prior = data[mask_1y_atm]['impl_volatility'].mean() if mask_1y_atm.any() else 0.20
    
    # Prior for β₂: From 1-month and 1-year ATM IVs
    mask_1m_atm = (data['tau'].between(0.08, 0.12)) & (data['moneyness'].abs() < 0.05)
    atm_1m = data[mask_1m_atm]['impl_volatility'].mean() if mask_1m_atm.any() else beta_1_prior
    atm_1y = beta_1_prior
    beta_2_prior = (atm_1y - atm_1m) / np.exp(-np.sqrt(4.0/12.0))
    
    # Priors for β₃, β₅: Previous day's estimates (if available)
    beta_3_prior = prev_betas[2] if prev_betas is not None else 0.0
    beta_5_prior = prev_betas[4] if prev_betas is not None else 0.0
    
    # β₄ has no prior (set weight to 0)
    
    # ========================================
    # Augmented System: [Y; β_prior] = [X; R]β + [ε; δ]
    # ========================================
    
    # Prior vector and matrix R
    beta_prior = np.array([beta_1_prior, beta_2_prior, beta_3_prior, 0.0, beta_5_prior])
    R = np.eye(5)  # Identity matrix for simple priors
    
    # Prior weights (diagonal of Ω⁻¹ for prior part)
    # Higher weight = stronger prior
    prior_weights = np.array([
        10.0,  # β₁: strong prior (from market)
        5.0,   # β₂: moderate prior (from market)
        2.0,   # β₃: weak prior (from previous day)
        0.0,   # β₄: no prior
        2.0    # β₅: weak prior (from previous day)
    ])
    
    # Observation weights (all equal for simplicity)
    obs_weights = np.ones(len(Y))
    
    # Construct augmented system
    X_aug = np.vstack([X, R * np.sqrt(prior_weights[:, np.newaxis])])
    Y_aug = np.concatenate([Y, beta_prior * np.sqrt(prior_weights)])
    
    # Solve weighted least squares (implements GLS estimator from §3.3)
    beta_hat, _, _, _ = np.linalg.lstsq(X_aug, Y_aug, rcond=None)
    
    return beta_hat


# ========================================
# Full Time Series Estimation
# ========================================

def extract_beta_factors_timeseries(df_volsurf):
    """
    Extract β factors for all dates in the dataset.
    
    Returns:
    --------
    features_df : DataFrame
        Daily time series of β₁, β₂, β₃, β₄, β₅
    """
    dates = sorted(df_volsurf['date'].unique())
    
    beta_timeseries = []
    prev_betas = None
    
    for date in dates:
        # Fit model for this date
        beta_hat = fit_iv_surface_daily(df_volsurf, date, prev_betas)
        
        if beta_hat is not None:
            beta_timeseries.append({
                'date': date,
                'beta_1_level': beta_hat[0],
                'beta_2_term_slope': beta_hat[1],
                'beta_3_money_slope': beta_hat[2],
                'beta_4_smile_atten': beta_hat[3],
                'beta_5_smirk': beta_hat[4]
            })
            prev_betas = beta_hat  # Use for next day's prior
        else:
            # If fitting fails, use previous day's values
            if prev_betas is not None:
                beta_timeseries.append({
                    'date': date,
                    'beta_1_level': prev_betas[0],
                    'beta_2_term_slope': prev_betas[1],
                    'beta_3_money_slope': prev_betas[2],
                    'beta_4_smile_atten': prev_betas[3],
                    'beta_5_smirk': prev_betas[4]
                })
    
    features_df = pd.DataFrame(beta_timeseries)
    features_df.set_index('date', inplace=True)
    
    return features_df


# ========================================
# Usage Example
# ========================================

# Load volatility surface data
df_volsurf = load_volsurf(ticker='SPX', start_date='2010-01-01', end_date='2024-12-31')

# Extract β factors for F1-F5
beta_features = extract_beta_factors_timeseries(df_volsurf)

# Features F1-F5 are now the daily fitted β values
features['beta_1_level'] = beta_features['beta_1_level']          # F1
features['beta_2_term_slope'] = beta_features['beta_2_term_slope']  # F2
features['beta_3_money_slope'] = beta_features['beta_3_money_slope'] # F3
features['beta_4_smile_atten'] = beta_features['beta_4_smile_atten'] # F4
features['beta_5_smirk'] = beta_features['beta_5_smirk']          # F5
```

---

**Why This Approach is Superior:**

1. **Theoretical Rigor:** Uses the exact parametric model from your course lectures (François et al., 2022)
2. **Information Extraction:** β factors capture the entire surface dynamics, not just specific points
3. **Dimensionality Reduction:** 5 parameters describe thousands of option prices
4. **Economic Interpretation:** Each β has clear financial meaning (level, slope, skew, etc.)
5. **Stability:** Bayesian priors prevent erratic parameter behavior
6. **Model-Free to Model-Based:** Bridge between static representation and dynamic forecasting

---

### Category B: Historical Volatility Features (6 features)

Realized volatility calculated from past returns provides baseline for comparing to implied vol.

| # | Feature Name | Calculation | Data Source | SQL File | Description |
|---|--------------|-------------|-------------|----------|-------------|
| **F7** | `realized_vol_30d` | `std(returns[-30:]) * sqrt(252)` | `secprd` | `optionm_secprd.sql` | Historical volatility (30-day window) |
| **F8** | `bipower_variation_30d` | `(π/2) * Σ\|r_t\|\|r_{t-1}\| * sqrt(252)` | `secprd` | `optionm_secprd.sql` | Continuous volatility component (jump-robust) |
| **F9** | `jump_variation_30d` | `max(realized_vol² - bipower_var², 0)` | `secprd` | `optionm_secprd.sql` | Estimated jump contribution |
| **F10** | `iv_rv_spread` | `iv_atm_30d - realized_vol_30d` | `volsurf` + `secprd` | Both files | Volatility risk premium |
| **F11** | `vol_of_vol` | `std(realized_vol_5d[-20:])` | `secprd` | `optionm_secprd.sql` | Volatility of volatility |
| **F12** | `parkinson_vol_30d` | `sqrt(Σ[log(high/low)²]) * sqrt(252/30)` | `secprd` | `optionm_secprd.sql` | Range-based volatility estimator |

**Calculation Details (F7-F12):**

```python
# Load security price data (daily)
df_secprd = load_secprd(ticker='SPX', start_date='2010-01-01', end_date='2024-12-31')

# Load high-frequency intraday data (5-minute returns)
# Required for accurate BV estimation (practical standard)
df_intraday = load_intraday_data(ticker='SPX', frequency='5min', 
                                  start_date='2010-01-01', end_date='2024-12-31')

# Calculate daily log returns
df_secprd['log_return'] = np.log(df_secprd['close'] / df_secprd['close'].shift(1))

# ========================================
# F7: Realized Variance (30-day average)
# ========================================
# Uses close-to-close daily returns
# This captures TOTAL variation (continuous + jumps)
features['realized_vol_30d'] = df_secprd['log_return'].rolling(30).std() * np.sqrt(252)

# ========================================
# F8: Bipower Variation (30-day average)
# ========================================
# CRITICAL: Use 5-minute intraday returns (practical standard)
# Following Barndorff-Nielsen & Shephard (2004, 2006)

def calculate_daily_bipower_variation(intraday_df, date):
    """
    Calculate daily BV using 5-minute returns.
    
    Why 5-minute? (from B2_Aspects_of_Volatility §4.2-4.3):
    - High enough frequency to capture continuous variation
    - Low enough to avoid microstructure noise (bid-ask bounce)
    - Standard in academic literature and practice
    """
    # Get all 5-minute returns for this trading day
    day_returns = intraday_df[intraday_df['date'] == date]['log_return_5min'].values
    
    if len(day_returns) < 2:
        return np.nan
    
    # Bipower Variation: (π/2) * Σ|r_t| * |r_{t-1}|
    abs_returns = np.abs(day_returns)
    bv_daily = (np.pi / 2) * np.sum(abs_returns[1:] * abs_returns[:-1])
    
    return bv_daily

# Calculate daily BV for each trading day
daily_bv = []
for date in df_secprd['date']:
    bv = calculate_daily_bipower_variation(df_intraday, date)
    daily_bv.append(bv)

df_secprd['daily_bv'] = daily_bv

# Convert to annualized volatility and take 30-day average
# BV is in variance units, so take sqrt to get vol, then annualize
features['bipower_variation_30d'] = np.sqrt(df_secprd['daily_bv'].rolling(30).mean() * 252)

# ========================================
# F9: Jump Variation (30-day average)
# ========================================
# Isolates DISCRETE jump contribution
# This is critical for Model C (tail risk classifier)

# First, calculate daily RV using 5-minute returns for consistency
def calculate_daily_realized_variance(intraday_df, date):
    """Calculate daily RV using 5-minute returns."""
    day_returns = intraday_df[intraday_df['date'] == date]['log_return_5min'].values
    if len(day_returns) < 2:
        return np.nan
    return np.sum(day_returns ** 2)

daily_rv = []
for date in df_secprd['date']:
    rv = calculate_daily_realized_variance(df_intraday, date)
    daily_rv.append(rv)

df_secprd['daily_rv'] = daily_rv

# Jump component: max(RV - BV, 0) per day, then average over 30 days
# Following B-N-S (2006): ensure non-negativity
df_secprd['daily_jump_var'] = np.maximum(df_secprd['daily_rv'] - df_secprd['daily_bv'], 0)

# Convert to annualized volatility
features['jump_variation_30d'] = np.sqrt(df_secprd['daily_jump_var'].rolling(30).mean() * 252)

# ========================================
# F10: IV-RV Spread (Volatility Risk Premium)
# ========================================
# Connects forward-looking IV (from β₁ factor) to backward-looking RV
features['iv_rv_spread'] = features['beta_1_level'] - features['realized_vol_30d']

# ========================================
# F11: Volatility of Volatility
# ========================================
# Measures uncertainty about volatility itself
realized_vol_5d = df_secprd['log_return'].rolling(5).std() * np.sqrt(252)
features['vol_of_vol'] = realized_vol_5d.rolling(20).std()

# ========================================
# F12: Parkinson Range-Based Volatility
# ========================================
# More efficient than close-to-close (Parkinson, 1980)
df_secprd['parkinson_component'] = (np.log(df_secprd['high'] / df_secprd['low'])) ** 2
features['parkinson_vol_30d'] = np.sqrt(
    df_secprd['parkinson_component'].rolling(30).sum() / (4 * 30 * np.log(2))
) * np.sqrt(252)
```

**Key Implementation Notes:**

1. **Why 5-minute returns for BV?** (from B2_Aspects_of_Volatility §4.2-4.3)
   - **Too high frequency** (1-min, tick-by-tick): Contaminated by microstructure noise (bid-ask bounce)
   - **Too low frequency** (daily): Loses ability to separate jumps from continuous variation
   - **5-minute = sweet spot**: Standard in academic literature, balances accuracy vs noise

2. **Data requirements:**
   - Daily data (close-to-close): Already available from `secprd`
   - Intraday 5-minute data: May need to source from Bloomberg, Refinitiv, or WRDS TAQ database

3. **Computational efficiency:**
   - Calculate daily BV/RV once, then use rolling averages
   - Store intermediate results to avoid recalculation

---

**Why Bipower Variation and Jump Separation Matter:**

**Theoretical Foundation (B2_Aspects_of_Volatility §2.3, §3.4-3.5):**

The quadratic variation decomposition separates total price variability into two fundamentally different sources:

$$\text{QV}_{t,t+\tau} = \underbrace{\int_t^{t+\tau} V_s \, ds}_{\substack{\text{Continuous diffusion} \\ \text{(F8: Bipower Variation)}}} + \underbrace{\sum_{i=N_t}^{N_{t+\tau}} Y_i^2}_{\substack{\text{Discrete jumps} \\ \text{(F9: Jump Variation)}}}$$

This distinction is **critical** because continuous and jump risks require fundamentally different hedging approaches.

---

**How These Features Are Used in Our Models:**

### **1. Model A (Volatility Forecaster) - All 6 Features as Predictors**

**Input Features:** F7, F8, F9, F10, F11, F12 → **Output:** 30-day forward realized volatility

**XGBoost will learn patterns like:**
- When **F9 (jumps) is high** → Future volatility tends to be **higher and more persistent**
  - Jumps signal regime changes (crisis mode)
  - Post-jump periods have elevated continuous volatility
  
- When **F8 (continuous) is high but F9 (jumps) is low** → Future volatility **mean-reverts faster**
  - Smooth trending volatility without structural breaks
  - Can model with shorter-horizon hedges

- When **F10 (IV-RV spread) is negative** → Market underprices risk
  - Future realized vol often higher than current IV suggests
  - Opportunity to buy cheap protection before volatility spike

- When **F11 (vol-of-vol) is high** → **Higher forecast uncertainty**
  - Model will have wider prediction intervals (if using Model B)
  - Signals unstable regime

**Feature Importance Example (expected):**
```
F9 (jump_variation):      25% importance ← Strongest predictor
F7 (realized_vol):        20% importance ← Baseline
F8 (bipower_variation):   18% importance ← Continuous component
F10 (iv_rv_spread):       15% importance ← Market mispricing
F11 (vol_of_vol):         12% importance ← Regime instability
F12 (parkinson_vol):      10% importance ← Intraday range info
```

---

### **2. Model C (Tail Risk Classifier) - F9 is CRITICAL**

**Input Features:** All 18 features → **Output:** P(tail event in next 30 days)

**F9 (jump_variation_30d) is the KEY feature for tail risk detection:**

```python
# Tail event definition:
tail_event = 1 if any of:
    - 30-day realized vol > 25%
    - Maximum 1-day return < -3%  ← This is a JUMP!
    - Maximum 5-day drawdown > 7%

# F9 directly captures recent jump activity
# High F9 → High P(future jumps) → High P(tail event)
```

**Decision Logic (Random Forest learns):**
```
If F9 > 2% (high recent jumps):
    └─ If F11 > 0.05 (high vol-of-vol):
        └─ P(tail_event) = 0.85  ← Very high risk
    └─ Else:
        └─ P(tail_event) = 0.65  ← Moderate risk

Else (F9 ≤ 2%, low recent jumps):
    └─ If F7 > 20% (high total vol):
        └─ P(tail_event) = 0.40  ← Diffusive risk only
    └─ Else:
        └─ P(tail_event) = 0.10  ← Low risk
```

**Why F9 matters for Model C:**
- **Jumps beget jumps:** Empirically, jump clusters (jump in one period → higher probability of jump in next period)
- **Tail risk indicator:** 1-day returns < -3% are almost always due to jumps, not diffusion
- **Regime signal:** High jump variation indicates market stress, structural uncertainty

---

### **3. Hedging Strategy Integration**

**The optimization engine uses Model A + Model C forecasts differently based on F8 vs F9:**

```python
# Get forecasts
vol_forecast = model_A.predict(features)  # Uses F7-F12
tail_prob = model_C.predict(features)      # Uses all features, F9 critical

# Analyze recent volatility composition
recent_continuous = features['bipower_variation_30d']  # F8
recent_jumps = features['jump_variation_30d']          # F9
jump_ratio = recent_jumps / (recent_continuous + recent_jumps)

# ============================================
# Decision Rule: Hedge Type Selection
# ============================================

if tail_prob > 0.70:  # High tail risk
    if jump_ratio > 0.3:  # Recent volatility dominated by jumps
        # Strategy: Deep OTM puts (crash insurance)
        put_strike_delta = 10  # 10Δ OTM put
        put_maturity = 60      # 60-day maturity (cover jump clusters)
        put_notional = 0.8     # Hedge 80% of equity
        
    else:  # High tail prob but low recent jumps (building stress)
        # Strategy: ATM puts (immediate protection)
        put_strike_delta = 50  # ATM put
        put_maturity = 30      # 30-day maturity
        put_notional = 0.6     # Hedge 60% of equity

elif tail_prob > 0.40:  # Moderate tail risk
    if jump_ratio > 0.3:  # Jumps present
        # Strategy: Collar (cost-efficient)
        put_strike_delta = 25  # 25Δ put
        call_strike_delta = 25 # Sell 25Δ call to finance
        put_maturity = 30
        put_notional = 0.4     # Hedge 40% of equity
        
    else:  # Diffusive volatility only
        # Strategy: Short-term ATM puts (cheaper, mean-reverts)
        put_strike_delta = 50  # ATM put
        put_maturity = 30      # Short maturity
        put_notional = 0.3     # Hedge 30% of equity

else:  # Low tail risk
    # Strategy: No hedge or minimal protection
    put_notional = 0.0
```

**Key Insight:** 
- **F8 (continuous) high, F9 (jumps) low** → Use shorter-dated ATM protection (volatility mean-reverts)
- **F9 (jumps) high** → Use longer-dated OTM protection (tail insurance, jump clusters)
- **F10 (VRP) low** → Increase hedge size (options are cheap)

---

**Summary: Feature Usage Flow**

```
Intraday 5-min data → Calculate F8 (BV), F9 (Jumps) using B-N-S methodology
                     ↓
Daily features F7-F12 computed
                     ↓
       ┌─────────────┴─────────────┐
       ↓                           ↓
   Model A                     Model C
   Predicts future vol         Flags tail risk
   (F9 = strong signal)        (F9 = critical)
       ↓                           ↓
       └─────────────┬─────────────┘
                     ↓
         Optimization Engine
         Selects hedge type based on:
         - Is risk continuous (F8) or jumpy (F9)?
         - Are options cheap (F10)?
         - Is regime unstable (F11)?
                     ↓
         Put strike, maturity, notional
```

**Course Connection:** This entire pipeline directly implements the quadratic variation decomposition theory from B2_Aspects_of_Volatility (Barndorff-Nielsen & Shephard, 2004, 2006), using 5-minute returns as the practical standard for estimation

---

### Category C: Option Market Microstructure Features (4 features)

These features capture **behavioral information** from option market participants - what institutional investors are doing (tail hedging demand), market sentiment (put/call ratios), and liquidity conditions (bid-ask spreads).

**Key Insight:** Unlike price-based features (Categories A & B), microstructure features reveal **actions and intentions** of market participants, providing forward-looking signals of tail risk and market stress.

| # | Feature Name | Calculation | Data Source | SQL File | Description | Criticality |
|---|--------------|-------------|-------------|----------|-------------|-------------|
| **F13** | `put_call_volume_ratio` | `put_volume / call_volume` | `opvold` | `optionm_opvold.sql` | Daily sentiment indicator | 🔥 Medium |
| **F14** | `put_call_oi_ratio` | `put_OI / call_OI` | `opvold` | `optionm_opvold.sql` | Longer-term positioning | 🔥 Medium |
| **F15** | `atm_put_bid_ask_spread` | `(ask - bid) / mid * 100` | `opprcd` | `optionm_opprcd.sql` | Liquidity & cost indicator | 🔥🔥 High |
| **F16** | `otm_put_volume_surge` | `volume(10Δ put) / MA_20(volume)` | `opprcd` | `optionm_opprcd.sql` | **Tail hedging demand** | 🔥🔥🔥 **CRITICAL** |

---

**Calculation Details (F13-F16):**

```python
# ========================================
# Load Data
# ========================================
df_opvold = load_opvold(ticker='SPX', start_date='2010-01-01', end_date='2024-12-31')
df_opprcd = load_opprcd(ticker='SPX', start_date='2010-01-01', end_date='2024-12-31')

# ========================================
# F13: Put-Call Volume Ratio
# ========================================
# Market sentiment: Daily put vs call trading activity
# High ratio (>1.5) → Fear/hedging demand
# Low ratio (<0.7) → Complacency/call buying

put_vol = df_opvold[df_opvold['cp_flag'] == 'P'].groupby('date')['volume'].sum()
call_vol = df_opvold[df_opvold['cp_flag'] == 'C'].groupby('date')['volume'].sum()
features['put_call_volume_ratio'] = put_vol / call_vol

# ========================================
# F14: Put-Call Open Interest Ratio
# ========================================
# Longer-term positioning: Accumulated hedges/exposures
# OI changes slowly → Shows sustained positioning shifts
# Complements F13 (volume = flow, OI = stock)

put_oi = df_opvold[df_opvold['cp_flag'] == 'P'].groupby('date')['open_interest'].sum()
call_oi = df_opvold[df_opvold['cp_flag'] == 'C'].groupby('date')['open_interest'].sum()
features['put_call_oi_ratio'] = put_oi / call_oi

# ========================================
# F15: ATM Put Bid-Ask Spread (%)
# ========================================
# CRITICAL for cost management and liquidity assessment
# Normal markets: 0.5%-1.5%
# Stressed markets: 3%-5%
# Crisis: >10% (market makers pull quotes)

# Filter for ATM puts with ~30 days to expiration
atm_puts = df_opprcd[
    (df_opprcd['cp_flag'] == 'P') &
    (df_opprcd['delta'].between(-0.55, -0.45)) &  # ATM: |delta| ≈ 0.50
    ((df_opprcd['exdate'] - df_opprcd['date']).dt.days.between(25, 35))  # 25-35 days
]

# Calculate spread as percentage of mid-price
atm_puts['mid'] = (atm_puts['best_bid'] + atm_puts['best_offer']) / 2
atm_puts['spread_pct'] = ((atm_puts['best_offer'] - atm_puts['best_bid']) / 
                           atm_puts['mid'] * 100)

# Daily average spread
features['atm_put_bid_ask_spread'] = atm_puts.groupby('date')['spread_pct'].mean()

# ========================================
# F16: OTM Put Volume Surge (CRITICAL)
# ========================================
# MOST IMPORTANT microstructure feature
# Measures institutional tail hedging activity
# 10Δ OTM puts = pure crash insurance (only pay in extreme moves)

# Filter for 10-delta OTM puts
otm_puts = df_opprcd[
    (df_opprcd['cp_flag'] == 'P') &
    (df_opprcd['delta'].between(-0.15, -0.05))  # 10Δ: |delta| ≈ 0.10
]

# Daily volume of 10Δ OTM puts
otm_put_vol = otm_puts.groupby('date')['volume'].sum()

# Calculate 20-day moving average (baseline)
otm_put_vol_ma20 = otm_put_vol.rolling(20, min_periods=10).mean()

# Surge ratio: Today's volume / 20-day average
# Values > 2.5 indicate surge in tail hedging demand
features['otm_put_volume_surge'] = otm_put_vol / otm_put_vol_ma20

# Handle edge cases
features['otm_put_volume_surge'] = features['otm_put_volume_surge'].fillna(1.0).clip(upper=10.0)
```

---

**Why Microstructure Features Matter:**

**Theoretical Motivation:**

Unlike price-based features (Categories A & B) that reflect **market outcomes**, microstructure features capture **market participant behavior** - the actions and intentions of traders, especially institutional investors.

**Key Academic Literature:**
- **Gârleanu, Pedersen & Poteshman (2009):** "Demand-Based Option Pricing" - Shows option demand affects prices
- **Bollen & Whaley (2004):** Put-call ratio predicts returns
- **Cremers & Weinbaum (2010):** "Deviations from Put-Call Parity and Stock Return Predictability"

**Intuition:** When pension funds and hedge funds aggressively buy 10Δ OTM puts (F16 surges), they're revealing private information or risk assessments. Following the "smart money" can improve tail risk prediction.

---

**How These Features Are Used in Our Models:**

### **1. Model A (Volatility Forecaster) - Behavioral Signals**

**Input Features:** All 18 features → **Output:** 30-day forward realized volatility

**XGBoost learns microstructure patterns:**

```python
# Pattern 1: OTM Put Surge → Elevated Future Volatility
if F16 > 2.5:  # Surge in tail hedging
    → Future vol ↑ 15-25% on average (empirical)
    → Persistence: Elevated for 2-4 weeks
    
    # Why? Two mechanisms:
    # (1) Smart money signal (institutions know something)
    # (2) Market maker hedging pressure (sell futures → price drop)

# Pattern 2: Wide Spreads → Uncertainty
if F15 > 3%:  # Wide bid-ask spreads
    → Future vol ↑ 10-20%
    → Market makers sense danger (adverse selection fear)
    
# Pattern 3: Sentiment Extremes (Contrarian)
if F13 < 0.6:  # Low put-call ratio (complacency)
    → Higher probability of vol spike
    → Mean-reversion from complacent regime
    
if F13 > 2.0:  # Extreme fear
    → Vol often at peak (short-term contrarian signal)
```

**Feature Importance (Expected):**
```
Within Category C:
F16 (otm_put_surge):      8-10% total importance  ← Strongest in category
F15 (bid_ask_spread):     3-4%
F13 (put_call_vol):       2-3%
F14 (put_call_oi):        1-2%
```

---

### **2. Model C (Tail Risk Classifier) - F16 is PRIMARY Indicator**

**Input Features:** All 18 features → **Output:** P(tail event in next 30 days)

**F16 (otm_put_volume_surge) is the KEY microstructure signal for tail risk:**

```python
# Tail event definition reminder:
tail_event = 1 if any of:
    - 30-day realized vol > 25%
    - Maximum 1-day return < -3%  ← Crash
    - Maximum 5-day drawdown > 7%

# ============================================
# Random Forest Decision Logic (learned from data)
# ============================================

# Node 1: Check OTM put demand
if F16 > 3.0:  # Extreme surge (>3× normal volume)
    │
    ├─ if F9 > 2%:  # AND recent jumps occurred
    │   └─ P(tail_event) = 0.90  ← VERY HIGH (both signals)
    │
    └─ else:  # No recent jumps yet
        └─ if F15 > 4%:  # But spreads are wide
            └─ P(tail_event) = 0.80  ← HIGH (building stress)
            
elif F16 > 2.0:  # Moderate surge (2-3× normal)
    │
    ├─ if F13 > 1.8:  # AND high put-call ratio
    │   └─ P(tail_event) = 0.65  ← MODERATE-HIGH
    │
    └─ else:
        └─ P(tail_event) = 0.45  ← MODERATE
        
else:  # F16 ≤ 2.0 (normal OTM put demand)
    │
    └─ if F9 > 3%:  # But recent jumps high
        └─ P(tail_event) = 0.60  ← MODERATE (jumps without surge)
    └─ else:
        └─ P(tail_event) = 0.15  ← LOW
```

**Why F16 Works for Tail Risk:**

1. **Forward-Looking:** Institutional buying of OTM puts happens **before** crashes
   - Example: March 2020 COVID crash - F16 surged in early Feb
   
2. **Informed Traders:** Pension funds and hedge funds have research teams
   - They aggregate diverse information sources
   - Their collective action is a powerful signal

3. **Self-Fulfilling:** Market maker hedging creates downward pressure
   - When OTM put volume is high, market makers short futures to hedge
   - This selling pressure can trigger the very crash being hedged

**Empirical Pattern (Literature):**
```
Academic finding (Gârleanu et al., 2009):
- OTM put demand surge → Next 2-4 weeks: -2% to -5% returns on average
- Mechanism: Demand pressure + market maker hedging flow
```

---

### **3. Cost Management & Optimization Integration**

**The optimization engine uses microstructure features for EXECUTION DECISIONS:**

```python
# ============================================
# Step 1: Get ML Predictions
# ============================================
vol_forecast = model_A.predict(features)
tail_prob = model_C.predict(features)

# ============================================
# Step 2: Assess Market Conditions (F15, F16)
# ============================================
current_spread = features['atm_put_bid_ask_spread']  # F15
otm_surge = features['otm_put_volume_surge']          # F16

# ============================================
# Step 3: Hedge Decision with Cost Adjustment
# ============================================

if tail_prob > 0.70:  # High tail risk (from Model C)
    
    # Check execution environment
    if current_spread > 4%:  # Wide spreads (F15)
        # Market is stressed + illiquid → Expensive execution
        # Two options:
        
        if otm_surge > 3.0:  # F16 confirms (smart money buying)
            # Everyone is trying to hedge → Must act NOW despite cost
            put_strike_delta = 10   # Deep OTM
            put_maturity = 60       # Longer maturity
            put_notional = 0.7      # Reduce slightly due to cost
            execution_urgency = 'HIGH'  # Execute immediately
            
        else:  # No surge (F16 < 3.0)
            # We might be early → Can be patient
            put_strike_delta = 25   # Less OTM (more liquid)
            put_maturity = 30       # Shorter maturity
            put_notional = 0.5      # Scale down due to cost
            execution_urgency = 'MEDIUM'  # Wait for better spread
            
    else:  # Tight spreads (F15 < 2%)
        # Good execution environment → Act aggressively
        put_strike_delta = 10
        put_maturity = 60
        put_notional = 0.8
        execution_urgency = 'HIGH'

elif tail_prob > 0.40:  # Moderate tail risk
    
    if otm_surge > 2.5 and current_spread < 2%:
        # Smart money is hedging + good execution → Join them
        put_strike_delta = 25   # 25Δ OTM
        put_maturity = 30
        put_notional = 0.4
        execution_urgency = 'HIGH'
        
    else:
        # Wait for better setup
        put_notional = 0.2  # Minimal hedge
        
else:  # Low tail risk
    put_notional = 0.0  # No hedge

# ============================================
# Step 4: Estimate Total Cost (Including F15)
# ============================================
base_premium = black_scholes_price(S, K, vol_forecast, r, T)

# Transaction cost = Base premium + Half-spread slippage
transaction_cost = base_premium * (1 + current_spread / 200)

# Check budget constraint (2% annual hedging budget)
monthly_budget = portfolio_value * 0.02 / 12

if transaction_cost * put_notional * portfolio_value > monthly_budget:
    # Scale down to respect budget
    put_notional *= (monthly_budget / (transaction_cost * portfolio_value))
```

**Key Insights from Microstructure Integration:**

1. **F15 (Spreads) → Execution Cost:**
   - Wide spreads → Either pay up (if F16 confirms urgency) or wait
   - This is realistic for institutional investors

2. **F16 (OTM Surge) → Urgency Signal:**
   - High F16 + High tail_prob → Act immediately (smart money is moving)
   - Low F16 + Moderate tail_prob → Can wait for better entry

3. **Combined Signal Strength:**
   ```
   Strongest Signal (P(tail) > 0.90):
   - F16 > 3.0 (OTM surge)
   - F9 > 2% (recent jumps)
   - F15 > 3% (wide spreads)
   - All three confirm → CRISIS BUILDING
   ```

---

### **4. Interaction Effects (What XGBoost Learns)**

**Microstructure features interact with other categories:**

```python
# Interaction 1: F16 × F9 (OTM Surge × Jumps)
if F16 > 2.5 and F9 > 2%:
    → Synergy: Both forward-looking (F16) and backward-looking (F9) signal risk
    → Model A vol forecast ↑↑ (multiplicative effect)
    
# Interaction 2: F15 × F10 (Spread × VRP)
if F15 > 3% and F10 < 0%:
    → Wide spreads + negative VRP (IV < RV)
    → Paradox: Options appear cheap but spreads are wide
    → Signal: Market makers fear adverse selection
    → Model C tail_prob ↑

# Interaction 3: F16 × β5 (OTM Surge × Smirk Factor)
if F16 > 3.0 and beta_5 > threshold:
    → Tail hedging demand + steep smirk in IV surface
    → Both option flow and prices confirm tail fear
    → Strongest combined signal
```

---

**Summary: Microstructure Feature Usage Flow**

```
Option Trading Data (opvold, opprcd)
           ↓
F13: Put-call volume   }
F14: Put-call OI       } → Sentiment indicators
           ↓
F15: ATM spread        → Liquidity/cost indicator
           ↓
F16: OTM put surge     → PRIMARY tail risk signal
           ↓
     ┌─────┴─────┐
     ↓           ↓
  Model A     Model C
  (Forecasts vol)  (Flags tail risk)
     ↓           ↓
     └─────┬─────┘
           ↓
   Optimization Engine
   Uses F15 for cost management
   Uses F16 for urgency assessment
           ↓
   Hedge Decision + Execution Plan
```

**Academic Justification for Your Report:**

> "Following Gârleanu, Pedersen & Poteshman (2009), we incorporate option market microstructure features that capture institutional demand for tail insurance. The surge in out-of-the-money put volume (F16) serves as a forward-looking indicator of tail risk, complementing the backward-looking jump component (F9) from realized volatility decomposition. Additionally, the ATM put bid-ask spread (F15) informs our optimization engine about execution costs and market liquidity, enabling realistic cost-aware hedging decisions that respect institutional budget constraints."

---

### Category D: Market Context & Risk Monitoring Features (3 features)

These features provide **market-wide context** (VIX level) and **portfolio-specific risk metrics** (price dynamics), serving complementary roles: VIX validates our option-derived features and provides independent benchmark, while price features monitor constraint compliance and directional risk.

| # | Feature Name | Calculation | Data Source | Description | Criticality |
|---|--------------|-------------|-------------|-------------|-------------|
| **F18** | `vix_level` | Current VIX index | CBOE | Market-wide implied volatility (30-day) | 🔥🔥 **HIGH** |
| **F19** | `spx_return_20d` | `(price[t] / price[t-20]) - 1` | `secprd` | Recent momentum (leverage effect) | 🔥 Medium |
| **F20** | `spx_max_drawdown_30d` | `min(price[t-30:t]) / max(price[t-30:t]) - 1` | `secprd` | **Recent worst loss** | 🔥🔥 **HIGH** |

---

**Calculation Details (F18-F20):**

```python
# ========================================
# External VIX Data (F18)
# ========================================
import pandas_datareader as pdr

# F18: VIX Level - Market-wide fear gauge
# Critical for: Independent validation of β₁, regime identification, cost prediction
vix = pdr.get_data_yahoo('^VIX', start='2010-01-01', end='2024-12-31')['Close']
features['vix_level'] = vix

# Typical ranges:
# VIX < 15:  Complacent (contrarian signal)
# VIX 15-20: Normal
# VIX 20-30: Elevated
# VIX > 30:  Crisis mode

# ========================================
# Price Dynamics (F19-F20)
# ========================================

# F19: 20-day Return - Momentum signal
# Critical for: Leverage effect (negative returns → higher vol), contrarian signals
features['spx_return_20d'] = df_secprd['close'].pct_change(20)

# F20: Maximum Drawdown (30-day) - CRITICAL for constraint monitoring
# Critical for: Tracking proximity to 15% max DD constraint, tail event identification
def max_drawdown_30d(prices):
    """
    Calculate maximum peak-to-trough loss over rolling 30-day window.
    
    This is ESSENTIAL for risk management:
    - Directly monitors 15% max drawdown constraint
    - Triggers urgent hedging when approaching limit
    - Complements tail risk classifier (Model C)
    """
    rolling_max = prices.rolling(30, min_periods=1).max()
    drawdown = (prices - rolling_max) / rolling_max
    return drawdown.rolling(30).min()

features['spx_max_drawdown_30d'] = max_drawdown_30d(df_secprd['close'])

# Example interpretation:
# F20 = -12% → Within 3% of 15% constraint → URGENT protection needed
# F20 = -5%  → Moderate loss, 10% cushion remaining
```

---

**Why These Features Matter:**

**Strategic Rationale:**

Category D serves two distinct but complementary purposes:

1. **External Validation (F18):** VIX provides market-wide consensus on volatility, independent of your OptionMetrics data. This prevents model overfitting to specific data quirks and validates your β₁ (ATM IV level) estimates.

2. **Constraint Monitoring (F19-F20):** Price features directly track portfolio performance and regulatory limits. F20 (max drawdown) is **non-optional** given your 15% max DD constraint.

---

**How These Features Are Used in Our Models:**

### **1. Model A (Volatility Forecaster) - Context & Regimes**

**Input Features:** All 18 features → **Output:** 30-day forward realized volatility

**XGBoost learns market context patterns:**

```python
# Pattern 1: VIX as regime indicator
if F18 > 30:  # VIX in crisis mode
    → Future realized vol elevated but typically < VIX (mean reversion)
    → VIX overshoots realized vol by ~20-30% on average
    
if F18 < 15:  # VIX in complacency mode
    → Vulnerable to vol spike
    → Contrarian signal: Higher probability of vol increase

# Pattern 2: Leverage effect (F19)
if F19 < -5%:  # Negative momentum
    → Future vol ↑ 15-25% (leverage effect)
    → Down markets = higher volatility
    → Interaction with F9: If jumps high, vol spike larger

# Pattern 3: Drawdown context (F20)
if F20 < -10%:  # Significant recent losses
    → Recent high-vol environment
    → Vol tends to persist (regime changed)
    → Model A: Keep forecast elevated
```

**Feature Importance (Expected):**
```
Within Category D:
F18 (VIX):        10-15% total importance  ← Strongest in category
F20 (Max DD):     6-8%   ← Critical for risk
F19 (Return):     3-5%   ← Momentum/leverage
```

---

### **2. Model C (Tail Risk Classifier) - Validation & Triggers**

**Input Features:** All 18 features → **Output:** P(tail event in next 30 days)

**VIX and drawdown provide critical context:**

```python
# ============================================
# Node 1: Check VIX regime
# ============================================
if F18 > 35:  # VIX very high (crisis already)
    │
    ├─ if F20 < -10%:  # AND already in drawdown
    │   │
    │   ├─ if F16 > 2.5:  # AND still seeing OTM put surge
    │   │   └─ P(tail_event) = 0.90  ← Crisis continuing
    │   │
    │   └─ else:  # No surge (smart money backing off)
    │       └─ P(tail_event) = 0.55  ← Potentially peaking
    │
    └─ else:  # VIX high but no drawdown yet
        └─ P(tail_event) = 0.70  ← Building risk

elif F18 < 20:  # VIX in normal/low range
    │
    ├─ if F16 > 3.0:  # BUT OTM put surge (smart money hedging)
    │   └─ if F19 < -5%:  # AND negative momentum (leverage effect)
    │       └─ P(tail_event) = 0.75  ← Divergence signal (STRONG)
    │
    └─ else:
        └─ if F20 < -8%:  # Recent drawdown without VIX spike
            └─ P(tail_event) = 0.60  ← Slow grind down
        └─ else:
            └─ P(tail_event) = 0.15  ← Low risk

# ============================================
# Key Pattern: F20 (Max DD) triggers urgent assessment
# ============================================
if F20 < -12%:  # Within 3% of 15% constraint
    # Tail event ACTIVE or imminent
    # Override other signals → High probability regardless
    P(tail_event) = max(P(tail_event), 0.80)
```

**Why F18 (VIX) and F20 (Max DD) are critical for Model C:**

1. **F18 validates other signals:**
   - If F9 (jumps) high but VIX low → Possible data issue or local jump
   - If F16 (OTM surge) high and VIX high → Confirms crisis
   
2. **F20 directly measures tail event:**
   - Tail event definition: "5-day drawdown > 7%"
   - F20 (30-day max DD) superset of this
   - If F20 < -7%, tail event ALREADY occurred
   - Question becomes: Will it continue?

---

### **3. Risk Management & Optimization Integration**

**The optimization engine uses Category D features for THREE purposes:**

#### **A. Validation & Sanity Checks (F18):**

```python
# Before making hedge decisions, validate internal consistency
beta_1 = features['beta_1_level']  # Your fitted ATM IV
vix = features['vix_level']        # Market VIX

# Sanity check:
if abs(beta_1 - vix/100) > 0.15:  # >15% divergence
    # Either:
    # (1) Data quality issue → Investigate
    # (2) Model fitting error → Re-fit β factors
    # (3) SPX-specific vs market-wide divergence → Adjust
    
    log_warning(f"β₁ = {beta_1:.2%}, VIX = {vix:.1f}")
    # May need to reduce confidence in β₁
```

#### **B. Regime-Dependent Decision Rules (F18):**

```python
# Get ML predictions
vol_forecast = model_A.predict(features)
tail_prob = model_C.predict(features)

# Assess market regime
vix = features['vix_level']  # F18

# ============================================
# Regime 1: Crisis Mode (VIX > 30)
# ============================================
if vix > 30:
    # High VIX - substantial hedging needed
    if tail_prob > 0.70:
        put_notional = 0.8  # Maximum hedge
        put_maturity = 90   # Long maturity
    else:
        put_notional = 0.5  # Moderate hedge
        put_maturity = 60   # Medium maturity

# ============================================
# Regime 2: Complacency Mode (VIX < 15)
# ============================================
elif vix < 15:
    # Low VIX - check if models signal hidden risk
    if tail_prob > 0.50 or F16 > 2.5:
        # Models or institutional flow signal risk despite low VIX
        # Opportunity: Buy protection while cheap
        put_notional = 0.6  # Buy protection while cheap
        put_strike_delta = 10  # OTM (leverage)
        execution_urgency = 'HIGH'  # Before others panic
    elif tail_prob > 0.40:
        # Moderate model concern
        put_notional = 0.3  # Light hedge
```

#### **C. Constraint Monitoring & Urgent Actions (F20 - CRITICAL):**

```python
# F20 is directly tied to optimization constraint
current_dd = features['spx_max_drawdown_30d']  # F20
max_allowed_dd = -0.15  # 15% constraint

# Calculate proximity to constraint
remaining_cushion = max_allowed_dd - current_dd
urgency_score = 1.0 / max(abs(remaining_cushion), 0.01)

# ============================================
# URGENT: Within 3% of constraint
# ============================================
if remaining_cushion > -0.03:  # e.g., current_dd = -12%
    # OVERRIDE normal optimization
    # PRIORITY: Prevent breaching 15% limit
    
    # Force aggressive hedging regardless of cost
    put_notional = min(1.0, 0.5 + urgency_score * 0.3)
    put_strike_delta = 5   # Very deep OTM (maximum protection)
    put_maturity = 90      # Long maturity
    
    # Document for compliance
    compliance_log = f"""
    CONSTRAINT PROXIMITY ALERT
    ═══════════════════════════
    Current Max DD: {current_dd:.2%}
    Constraint:     {max_allowed_dd:.2%}
    Cushion:        {remaining_cushion:.2%}
    
    ACTION: Increased hedge to {put_notional:.0%}
    RATIONALE: Prevent constraint breach
    TAIL PROB: {tail_prob:.2f}
    VIX LEVEL: {vix:.1f}
    """
    
    # Execute immediately (don't wait for better spreads)
    execute_hedge(put_notional, put_strike_delta, put_maturity, urgency='IMMEDIATE')

# ============================================
# NORMAL: Sufficient cushion
# ============================================
elif remaining_cushion < -0.06:  # e.g., current_dd = -9%
    # 6% cushion → Can optimize normally
    # Use tail_prob from Model C for hedge sizing
    put_notional = calculate_optimal_hedge(tail_prob, vol_forecast)
    
# ============================================
# MODERATE: 3-6% cushion
# ============================================
else:  # -6% < cushion < -3%
    # Moderate urgency → Tilt conservative
    base_notional = calculate_optimal_hedge(tail_prob, vol_forecast)
    put_notional = min(base_notional * 1.5, 1.0)  # 50% increase
```

---

### **4. Interaction Effects**

**Category D features interact with all other categories:**

```python
# Interaction 1: F18 (VIX) × β₁ (ATM IV level)
if vix/100 > beta_1 * 1.2:  # VIX 20%+ higher than our β₁
    → Market panic exceeds options pricing
    → Options may be relatively cheap (opportunity)
    → Model D (if implemented): Negative VRP forecast

# Interaction 2: F20 (Max DD) × F9 (Jumps)
if F20 < -10% and F9 > 3%:
    → Large drawdown composed of jumps (not grind)
    → Jump clustering risk (jumps beget jumps)
    → Model C: P(tail_event) ↑↑ (high probability continues)

# Interaction 3: F19 (Return) × F7 (Realized Vol)
if F19 < -5% and F7 > 20%:
    → Negative returns + high vol (classic crisis)
    → Leverage effect active
    → Model A: Future vol remains elevated
```

---

**Summary: Category D Feature Usage Flow**

```
External Data (VIX) + Price Data (SPX)
           ↓
F18: VIX level         → Regime identification + Validation
F19: Return            → Leverage effect + Momentum
F20: Max drawdown      → Constraint monitoring (CRITICAL)
           ↓
     ┌─────┴─────┐
     ↓           ↓
  Model A     Model C
  (Vol forecast)  (Tail risk)
     ↓           ↓
     └─────┬─────┘
           ↓
   Optimization Engine
   ├─ Validation (F18 vs β₁)
   ├─ Regime rules (F18, F19)
   └─ Constraint check (F20) ← OVERRIDE if urgent
           ↓
   Hedge Decision + Urgency Level
```

**Academic Justification for Your Report:**

> "We incorporate market-wide volatility indicators (VIX) as independent validation benchmarks for our option-derived features, following best practices in institutional risk management. The VIX level (F18) serves dual purposes: validating our fitted β₁ parameter from the IV surface model and identifying volatility regimes that condition our hedging rules. Critically, we include maximum drawdown (F20) as a direct monitoring metric for our 15% constraint, enabling real-time compliance tracking and triggering urgent protective actions when approaching regulatory limits. This integration ensures our ML-driven framework operates within realistic institutional constraints."

---

### Feature Engineering Summary Table

| Category | # Features | Primary Data Source | Key Insight | Course Connection |
|----------|------------|---------------------|-------------|-------------------|
| **A: IV Surface** | 5 | `volsurf` | **Fitted β₁-β₅ parametric factors** | B2_Implied_Volatility §3 |
| **B: Historical Vol** | 6 | `secprd` (+ 5-min intraday) | **Integrated variance + jump decomposition** | B2_Aspects_of_Volatility §2-3 |
| **C: Microstructure** | 4 | `opvold`, `opprcd` | **Tail hedging demand + liquidity** | Gârleanu et al. (2009) |
| **D: Market Context** | 3 | CBOE (VIX) + `secprd` | **External validation + constraint monitoring** | Risk regime + compliance |
| **TOTAL** | **18** | | | |

---

## 6. Optimization Problem Formulation

### Mathematical Specification

#### 6.1 Notation

**Sets:**
- \( T \) = Trading dates (monthly rebalancing)
- \( \Delta_K = \{0, 5, 10, 25, 50\} \) = Discrete put strike deltas
- \( \mathcal{M} = \{30, 60, 90\} \) = Discrete put maturities (days)

**Decision Variables (for each period \( t \in T \)):**
- \( w_t \) = Weight in equities (S&P 500), range: [0.85, 1.00]
- \( \delta_t \in \Delta_K \) = Put option strike delta
- \( m_t \in \mathcal{M} \) = Put option maturity
- \( h_t \in [0, 1] \) = Hedge ratio (% of equity notional hedged)

**Note:** Remaining capital \( (1 - w_t) \) is held in cash, earning risk-free rate \( r_f \). This cash buffer funds put premiums when tail risk is high.

**Parameters (from ML models):**
- \( \hat{\mu}_t^{eq} \) = Predicted equity return (Model A)
- \( \hat{\sigma}_t^{eq} \) = Predicted equity volatility (Model A)
- \( \sigma_t^{uncertainty} \) = Forecast uncertainty (Model B, width of prediction interval)
- \( \hat{p}_t^{tail} \) = Predicted tail event probability (Model C)
- \( \hat{\pi}_t \) = Predicted volatility risk premium (Model D)

**Market Data:**
- \( S_t \) = SPX spot price
- \( P_t(\delta, m) \) = Put option premium for strike delta \( \delta \), maturity \( m \)
- \( r_f \) = Risk-free rate (cash return, typically 3-month T-bill rate)

---

#### 6.2 Objective Function

**Goal:** Maximize risk-adjusted expected return with tail risk penalty

\[
\max_{w_t, \delta_t, m_t, h_t} \quad \mathbb{E}[R_t^p] - \lambda_{var} \cdot \text{Var}(R_t^p) - \lambda_{tail} \cdot \text{CVaR}_{95\%}(R_t^p)
\]

**Component 1: Expected Portfolio Return**

\[
\mathbb{E}[R_t^p] = w_t \cdot \hat{\mu}_t^{eq} + (1 - w_t) \cdot r_f - C_t^{hedge}
\]

**Translation:** Portfolio return = (equity weight × equity return) + (cash weight × risk-free rate) − hedge costs

Where hedge cost is:
\[
C_t^{hedge} = h_t \cdot \frac{P_t(\delta_t, m_t)}{S_t} \cdot \frac{365}{m_t}
\]
(Annualized cost of put protection)

**Component 2: Portfolio Variance (with uncertainty penalty)**

\[
\text{Var}(R_t^p) = (w_t)^2 \cdot \left[(\hat{\sigma}_t^{eq})^2 + \beta \cdot (\sigma_t^{uncertainty})^2\right]
\]

Where:
- \( \beta \) = Uncertainty aversion parameter (e.g., 0.5)
- Second term penalizes portfolios when forecast uncertainty is high
- Cash has zero variance by construction (risk-free)

**Component 3: Conditional Value at Risk (CVaR)**

\[
\text{CVaR}_{95\%}(R_t^p) \approx -w_t \cdot \hat{p}_t^{tail} \cdot L^{tail} + h_t \cdot \text{PutPayoff}(\delta_t, L^{tail})
\]

Where:
- \( L^{tail} \) = Expected loss in tail event (e.g., -0.12 or -12%)
- \( \text{PutPayoff}(\delta_t, L^{tail}) \) = Put option payoff in crisis
  \[
  \text{PutPayoff}(\delta_t, -12\%) \approx \max\left(K_{\delta_t} - S_t \cdot 0.88, 0\right) / S_t
  \]

---

#### 6.3 Constraints

**C1: Equity Weight Bounds**

\[
0.85 \leq w_t \leq 1.00
\]

**Interpretation:** Portfolio maintains 85-100% equity exposure. When tail risk is high, optimizer may reduce equity to 85%, with the freed 15% held in cash to fund put premiums. During calm periods, portfolio is fully invested (100% equity).

**C2: Maximum Drawdown Constraint**

\[
w_t \cdot R^{worst} + h_t \cdot \text{PutPayoff}(\delta_t, R^{worst}) \geq -0.15
\]

Where \( R^{worst} \) = Worst-case return scenario (e.g., -0.30 or -30%)

**Interpretation:** In a severe tail event, the combined equity + put position cannot lose more than 15%. This forces the optimizer to hedge sufficiently when equity exposure is high.

**C3: Annual Hedging Budget**

\[
\frac{1}{12} \sum_{\tau=t-11}^{t} C_{\tau}^{hedge} \leq 0.02
\]

(Rolling 12-month hedge cost ≤ 2% of portfolio value)

**C4: Tail Risk Limit (VaR Constraint)**

\[
\text{VaR}_{95\%}(R_t^p) \leq 0.08
\]

Implemented as:
\[
w_t \cdot \left(\hat{\mu}_t^{eq} - 1.65 \cdot \hat{\sigma}_t^{eq}\right) + h_t \cdot \text{PutPayoff}(\delta_t, \hat{\mu}_t^{eq} - 1.65 \cdot \hat{\sigma}_t^{eq}) \geq -0.08
\]

**Interpretation:** With 95% confidence, portfolio cannot lose more than 8% in one month. Cash buffer provides cushion.

**C5: Put Option Domain Constraints**

\[
\begin{align}
\delta_t &\in \{0, 5, 10, 25, 50\} \\
m_t &\in \{30, 60, 90\} \\
0 \leq h_t &\leq 1.00
\end{align}
\]

**C6: Turnover Limit (Transaction Costs)**

\[
|w_t - w_{t-1}| \leq 0.15
\]

(Max 15% equity weight change per month)

**Interpretation:** Prevents excessive trading. If previous month was 100% equity and ML predicts crisis, can reduce to 85% in one step. Gradual adjustments otherwise.

---

#### 6.4 Solution Algorithm

**Step 1: Continuous Relaxation**

Relax discrete variables:
\[
\delta_t \in [0, 50] \quad \text{(continuous)}, \quad m_t \in [30, 90] \quad \text{(continuous)}
\]

Solve convex quadratic program using `cvxpy`:

```python
import cvxpy as cp

# Decision variables
w_equity = cp.Variable()  # Equity weight (0.85 to 1.00)
delta = cp.Variable()  # Relaxed to continuous [0, 50]
maturity = cp.Variable()  # Relaxed to continuous [30, 90]
hedge_ratio = cp.Variable()  # Hedge ratio [0, 1]

# Implied: w_cash = (1 - w_equity), earns risk-free rate

# Objective (simplified for illustration)
expected_return = w_equity * mu_eq_forecast + (1 - w_equity) * r_f - hedge_cost
portfolio_var = w_equity**2 * (sigma_eq_forecast**2 + uncertainty_penalty)
cvar = compute_cvar(w_equity, hedge_ratio, delta, tail_prob_forecast)

objective = cp.Maximize(expected_return - lambda_var * portfolio_var - lambda_tail * cvar)

# Constraints
constraints = [
    w_equity >= 0.85, w_equity <= 1.00,  # C1: Equity bounds
    hedge_ratio >= 0, hedge_ratio <= 1.0,  # C5: Hedge ratio
    delta >= 0, delta <= 50,  # C5: Put delta range
    maturity >= 30, maturity <= 90,  # C5: Maturity range
    # C2: Max drawdown constraint
    w_equity * R_worst + hedge_ratio * put_payoff(delta, R_worst) >= -0.15,
    # C3: Hedge budget (rolling 12-month)
    hedge_cost <= 0.02 / 12 + (1 - w_equity),  # Can use freed equity for hedging
    # C4: VaR constraint
    w_equity * (mu_eq_forecast - 1.65*sigma_eq_forecast) >= -0.08,
    # C6: Turnover limit
    cp.abs(w_equity - w_equity_prev) <= 0.15,
]

# Solve
problem = cp.Problem(objective, constraints)
problem.solve(solver=cp.ECOS)

# Extract solution
optimal_delta_continuous = delta.value
optimal_maturity_continuous = maturity.value
```

**Step 2: Rounding to Discrete Solution**

```python
# Round to nearest feasible discrete value
discrete_deltas = [0, 5, 10, 25, 50]
optimal_delta = min(discrete_deltas, key=lambda x: abs(x - optimal_delta_continuous))

discrete_maturities = [30, 60, 90]
optimal_maturity = min(discrete_maturities, key=lambda x: abs(x - optimal_maturity_continuous))
```

**Step 3: Feasibility Check**

Verify that rounded solution satisfies all constraints. If not, use grid search:

```python
best_obj = -np.inf
for delta in [0, 5, 10, 25, 50]:
    for maturity in [30, 60, 90]:
        # Re-solve optimization with fixed delta, maturity
        obj_value = solve_with_fixed_discrete_vars(delta, maturity)
        if obj_value > best_obj:
            best_obj = obj_value
            best_delta = delta
            best_maturity = maturity
```

---

## 7. Backtesting Framework

### 7.1 Backtesting Overview

**Objective:** Simulate the strategy on historical data to evaluate performance, assuming decisions made in real-time without lookahead bias.

**Key Principle:** **Walk-Forward Validation**
- Train ML models on past data only
- Make predictions for next month
- Execute portfolio decisions
- Observe realized returns
- Roll forward 1 month, retrain, repeat

**Sample Period:** 2010-01-01 to 2024-12-31 (15 years)

**Training Period:** 2010-01-01 to 2020-12-31 (11 years)
- Used for model development, feature selection, and hyperparameter tuning
- 5-fold walk-forward cross-validation within this period for hyperparameter optimization
- Final models trained on full training period
- **Critical:** All model selection decisions made using training data only

**Test Period:** 2021-01-01 to 2024-12-31 (4 years, ~48 months)
- True out-of-sample evaluation
- Walk-forward validation with expanding window (starting from 11 years of data)
- Hyperparameters LOCKED (no tuning allowed on test data)
- Models retrained monthly with expanding window, but same hyperparameters
- **All reported results based on this period only**

**Rebalancing Frequency:** Monthly (first trading day of each month)

---

### 7.2 Backtesting Workflow (Step-by-Step)

#### Phase 1: Data Preparation (Preprocessing)

**Step 1.1: Load All Data Sources**

```python
# Load OptionMetrics data
df_volsurf = load_volsurf(ticker='SPX', start_date='2007-01-01', end_date='2024-12-31')
df_opvold = load_opvold(ticker='SPX', start_date='2007-01-01', end_date='2024-12-31')
df_opprcd = load_opprcd(ticker='SPX', start_date='2007-01-01', end_date='2024-12-31')
df_secprd = load_secprd(ticker='SPX', start_date='2007-01-01', end_date='2024-12-31')
df_volhist = load_historical_volatility(ticker='SPX', start_date='2007-01-01', end_date='2024-12-31')

# Load external data
vix = load_vix()  # From CBOE or Yahoo Finance
risk_free_rates = load_treasury_yields()  # 3-month T-bill from FRED (for cash return)
```

**Step 1.2: Engineer All 19 Features**

```python
# Create feature engineering pipeline
features_df = pd.DataFrame(index=df_secprd['date'].unique())

# Category A: IV Surface Fitted Factors (F1-F5)
features_df = features_df.join(extract_beta_factors_timeseries(df_volsurf))

# Category B: Historical Vol (F7-F12) - RV, BV, JUMP SEPARATION
features_df = features_df.join(calculate_historical_vol_features(df_secprd))

# Category C: Microstructure (F13-F16) - OTM surge, spreads, sentiment
features_df = features_df.join(calculate_microstructure_features(df_opvold, df_opprcd))

# Category D: Market Context (F18-F20) - VIX level + price dynamics
features_df = features_df.join(vix[['vix_level']])  # F18
features_df = features_df.join(calculate_price_features(df_secprd))  # F19-F20

# Remove NaN rows (from rolling calculations)
features_df = features_df.dropna()
```

**Step 1.3: Create Target Variables for ML Models**

```python
# Target for Model A: 30-day forward realized volatility
features_df['target_realized_vol_30d'] = calculate_forward_realized_vol(df_secprd, window=30)

# Target for Model B: Same, but will use quantile regression
features_df['target_quantile_10'] = features_df['target_realized_vol_30d']  # Same target, different loss
features_df['target_quantile_90'] = features_df['target_realized_vol_30d']

# Target for Model C: Tail event binary label
features_df['target_tail_event'] = (
    (features_df['target_realized_vol_30d'] > 0.25) |  # Vol spike > 25%
    (df_secprd['return'].rolling(30).min() < -0.03) |   # Any 1-day return < -3%
    (df_secprd['close'].rolling(30).apply(lambda x: (x[-1] / x.max()) - 1) < -0.07)  # 30d drawdown > 7%
).astype(int)

# Target for Model D: Volatility risk premium (IV - realized vol, 30d forward)
features_df['target_vrp'] = features_df['iv_atm_30d'] - features_df['target_realized_vol_30d']

# Drop rows where target is not available (end of dataset)
features_df = features_df.dropna(subset=['target_realized_vol_30d'])
```

---

#### Phase 2: Hyperparameter Tuning (Training Period Only)

**CRITICAL: This phase uses ONLY training data (2010-2020)**

```python
# =====================================================
# PHASE 2A: HYPERPARAMETER TUNING (TRAINING PERIOD)
# =====================================================
train_data = features_df[(features_df.index >= train_start) & 
                         (features_df.index <= train_end)]

# 5-fold walk-forward cross-validation within training period
cv_splits = [
    ('2010-01-01', '2015-12-31', '2016-01-01', '2016-12-31'),  # Train: 2010-2015, Val: 2016
    ('2010-01-01', '2016-12-31', '2017-01-01', '2017-12-31'),  # Train: 2010-2016, Val: 2017
    ('2010-01-01', '2017-12-31', '2018-01-01', '2018-12-31'),  # Train: 2010-2017, Val: 2018
    ('2010-01-01', '2018-12-31', '2019-01-01', '2019-12-31'),  # Train: 2010-2018, Val: 2019
    ('2010-01-01', '2019-12-31', '2020-01-01', '2020-12-31'),  # Train: 2010-2019, Val: 2020
]

# Grid search for hyperparameters (example for Model A)
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 500],
    'subsample': [0.8, 1.0]
}

best_hyperparameters = {}
for model_name in ['A', 'B', 'C', 'D']:
    best_params = grid_search_cv(
        train_data, 
        cv_splits, 
        param_grid, 
        model_type=model_name
    )
    best_hyperparameters[model_name] = best_params
    print(f"Best hyperparameters for Model {model_name}: {best_params}")

# Save hyperparameters (these are now LOCKED for test period)
with open('best_hyperparameters.json', 'w') as f:
    json.dump(best_hyperparameters, f)

print("\n✓ Hyperparameter tuning complete. Parameters locked for test period.")
```

---

#### Phase 3: Walk-Forward Backtesting Loop (Test Period)

**Step 3.1: Initialize Backtest**

```python
# Define backtest period
train_start = '2010-01-01'
train_end = '2020-12-31'  # Training period: 11 years
test_start = '2021-01-01'  # Test period: 4 years (true out-of-sample)
test_end = '2024-12-31'

# Rebalancing dates (first trading day of each month)
rebalance_dates = pd.date_range(test_start, test_end, freq='MS')  # Month start

# Initialize portfolio tracking
portfolio_value = 100  # Start with $100
portfolio_history = []

# Initialize holdings
current_equity_weight = 1.00  # Start fully invested in equity
current_put_position = {'delta': 0, 'maturity': 30, 'notional': 0}

# Performance tracking
transactions_log = []
```

**Step 3.2: Monthly Loop (Core Backtesting Logic - Test Period Only)**

**CRITICAL: All iterations below occur during test period (2021-2024)**

```python
for rebal_date in rebalance_dates:
    print(f"\n===== Rebalance Date: {rebal_date} =====")
    
    # -----------------------------
    # STEP 2.2.1: Define Train/Test Split
    # -----------------------------
    # Training data: all data up to (but not including) current rebalance date
    # This creates an expanding window starting from 11 years (2010-2020)
    train_df = features_df[features_df.index < rebal_date]
    
    # Verify we have at least the full initial training period (11 years)
    min_train_days = 11 * 252  # 11 years * 252 trading days ≈ 2772 days
    if len(train_df) < min_train_days:
        continue  # Skip early dates (should not happen if test starts in 2021)
    
    # Current date features (for prediction)
    current_features = features_df[features_df.index == rebal_date]
    
    if len(current_features) == 0:
        continue  # No data available for this date
    
    # -----------------------------
    # STEP 3.2.2: Train ML Models (on expanding window)
    # -----------------------------
    # Load hyperparameters that were tuned on training period (2010-2020)
    # These hyperparameters are FIXED - no retuning during test period
    with open('best_hyperparameters.json', 'r') as f:
        best_hyperparameters = json.load(f)
    
    X_train = train_df[feature_columns]
    
    # Model A: Realized Vol Forecast
    y_train_vol = train_df['target_realized_vol_30d']
    model_A = XGBRegressor(**best_hyperparameters['A'])  # Use fixed hyperparameters
    model_A.fit(X_train, y_train_vol)
    pred_realized_vol = model_A.predict(current_features[feature_columns])[0]
    
    # Model B: Quantile Regression (uncertainty)
    model_B_10 = XGBRegressor(objective='quantile:0.10', **best_hyperparameters['B'])
    model_B_90 = XGBRegressor(objective='quantile:0.90', **best_hyperparameters['B'])
    model_B_10.fit(X_train, y_train_vol)
    model_B_90.fit(X_train, y_train_vol)
    pred_vol_10th = model_B_10.predict(current_features[feature_columns])[0]
    pred_vol_90th = model_B_90.predict(current_features[feature_columns])[0]
    uncertainty = pred_vol_90th - pred_vol_10th
    
    # Model C: Tail Event Classifier
    y_train_tail = train_df['target_tail_event']
    model_C = RandomForestClassifier(**best_hyperparameters['C'])  # Use fixed hyperparameters
    model_C.fit(X_train, y_train_tail)
    pred_tail_prob = model_C.predict_proba(current_features[feature_columns])[0, 1]
    
    # Model D: VRP Forecast
    y_train_vrp = train_df['target_vrp']
    model_D = Lasso(**best_hyperparameters['D'])  # Use fixed hyperparameters
    model_D.fit(X_train, y_train_vrp)
    pred_vrp = model_D.predict(current_features[feature_columns])[0]
    
    print(f"  ML Predictions:")
    print(f"    Realized Vol (30d): {pred_realized_vol:.2%}")
    print(f"    Uncertainty: {uncertainty:.2%}")
    print(f"    Tail Event Prob: {pred_tail_prob:.2%}")
    print(f"    VRP: {pred_vrp:.2%}")
    
    # -----------------------------
    # STEP 3.2.3: Run Optimization
    # -----------------------------
    # Get current market data for optimization inputs
    current_spx_price = df_secprd[df_secprd['date'] == rebal_date]['close'].values[0]
    current_rf_rate = get_risk_free_rate(rebal_date)  # 3-month T-bill rate
    
    # Get option prices for different strikes/maturities
    option_prices = get_option_prices(df_opprcd, rebal_date, current_spx_price)
    
    # Solve optimization problem
    optimal_equity_weight, optimal_put = solve_optimization(
        pred_realized_vol=pred_realized_vol,
        uncertainty=uncertainty,
        tail_prob=pred_tail_prob,
        vrp=pred_vrp,
        option_prices=option_prices,
        rf_rate=current_rf_rate,
        constraints={
            'max_drawdown': 0.15,
            'hedge_budget': 0.02,
            'var_limit': 0.08
        }
    )
    
    print(f"  Optimal Allocation:")
    print(f"    Equity: {optimal_equity_weight:.2%}")
    print(f"    Cash: {(1 - optimal_equity_weight):.2%}")
    print(f"  Optimal Put:")
    print(f"    Delta: {optimal_put['delta']}Δ")
    print(f"    Maturity: {optimal_put['maturity']} days")
    print(f"    Hedge Ratio: {optimal_put['notional']:.2%}")
    
    # -----------------------------
    # STEP 3.2.4: Execute Trades (Transaction Costs)
    # -----------------------------
    # Calculate equity turnover (rebalancing cost)
    equity_turnover = abs(optimal_equity_weight - current_equity_weight)
    transaction_cost = equity_turnover * portfolio_value * 0.0005  # 5 bps per side
    
    # Update put position (purchase premium if hedging)
    if optimal_put['delta'] > 0:
        put_cost = optimal_put['notional'] * portfolio_value * optimal_equity_weight * \
                   (option_prices[optimal_put['delta']][optimal_put['maturity']] / current_spx_price)
    else:
        put_cost = 0
    
    # Total costs
    total_costs = transaction_cost + put_cost
    portfolio_value -= total_costs
    
    # Update holdings
    current_equity_weight = optimal_equity_weight
    current_put_position = optimal_put
    
    # Log transaction
    transactions_log.append({
        'date': rebal_date,
        'equity_weight': optimal_equity_weight,
        'cash_weight': 1 - optimal_equity_weight,
        'put_delta': optimal_put['delta'],
        'put_maturity': optimal_put['maturity'],
        'hedge_ratio': optimal_put['notional'],
        'transaction_cost': transaction_cost,
        'put_cost': put_cost,
        'portfolio_value': portfolio_value
    })
    
    # -----------------------------
    # STEP 3.2.5: Calculate Returns Until Next Rebalance
    # -----------------------------
    next_rebal_date = rebal_date + pd.DateOffset(months=1)
    holding_period_dates = df_secprd[
        (df_secprd['date'] > rebal_date) &
        (df_secprd['date'] <= next_rebal_date)
    ]['date']
    
    for hold_date in holding_period_dates:
        # Get daily returns
        equity_return = df_secprd[df_secprd['date'] == hold_date]['return'].values[0]
        cash_return = current_rf_rate / 252  # Daily cash return (annualized rate / 252 days)
        
        # Calculate put option P&L
        if current_put_position['delta'] > 0:
            put_pnl = calculate_put_pnl(
                df_opprcd, 
                hold_date, 
                current_put_position, 
                current_spx_price
            )
        else:
            put_pnl = 0
        
        # Portfolio return = equity portion + cash portion + put P&L
        portfolio_return = (
            current_equity_weight * equity_return +
            (1 - current_equity_weight) * cash_return +
            put_pnl
        )
        
        # Update portfolio value
        portfolio_value *= (1 + portfolio_return)
        
        # Log daily performance
        portfolio_history.append({
            'date': hold_date,
            'portfolio_value': portfolio_value,
            'portfolio_return': portfolio_return,
            'equity_weight': current_equity_weight,
            'cash_weight': 1 - current_equity_weight,
            'put_delta': current_put_position['delta']
        })

# End of backtesting loop
```

---

#### Phase 4: Performance Evaluation (Test Period Only)

**Step 4.1: Calculate Strategy Metrics (2021-2024 ONLY)**

**CRITICAL: Report metrics only on test period to avoid overfitting bias**

```python
portfolio_df = pd.DataFrame(portfolio_history).set_index('date')

# ============================================
# FILTER FOR TEST PERIOD ONLY (2021-2024)
# ============================================
test_portfolio = portfolio_df[portfolio_df.index >= test_start]

# Cumulative return (test period only)
total_return = (test_portfolio['portfolio_value'].iloc[-1] / test_portfolio['portfolio_value'].iloc[0]) - 1

# Annualized return (test period only)
years = (test_portfolio.index[-1] - test_portfolio.index[0]).days / 365.25
annualized_return = (1 + total_return) ** (1 / years) - 1

# Volatility (test period only)
daily_returns = test_portfolio['portfolio_return']
annualized_vol = daily_returns.std() * np.sqrt(252)

# Sharpe ratio (test period only)
risk_free_rate = 0.02  # Assume 2% risk-free
sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol

# Maximum drawdown (test period only)
cumulative_returns = (1 + daily_returns).cumprod()
running_max = cumulative_returns.cummax()
drawdown = (cumulative_returns - running_max) / running_max
max_drawdown = drawdown.min()

# Calmar ratio (test period only)
calmar_ratio = annualized_return / abs(max_drawdown)

# Downside deviation (test period only)
downside_returns = daily_returns[daily_returns < 0]
downside_deviation = downside_returns.std() * np.sqrt(252)

# Sortino ratio (test period only)
sortino_ratio = (annualized_return - risk_free_rate) / downside_deviation

# Value at Risk (95%, test period only)
var_95 = daily_returns.quantile(0.05)

# Conditional VaR (CVaR / Expected Shortfall, test period only)
cvar_95 = daily_returns[daily_returns <= var_95].mean()

# Average hedging cost (test period only)
transactions_df = pd.DataFrame(transactions_log)
test_transactions = transactions_df[transactions_df['date'] >= test_start]
avg_annual_hedge_cost = test_transactions['put_cost'].sum() / test_portfolio['portfolio_value'].iloc[0] / years

print("\n========== TEST PERIOD PERFORMANCE (2021-2024) ==========")
print(f"Period: {test_portfolio.index[0].strftime('%Y-%m-%d')} to {test_portfolio.index[-1].strftime('%Y-%m-%d')}")
print(f"Total Return: {total_return:.2%}")
print(f"Annualized Return: {annualized_return:.2%}")
print(f"Annualized Volatility: {annualized_vol:.2%}")
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
print(f"Maximum Drawdown: {max_drawdown:.2%}")
print(f"Calmar Ratio: {calmar_ratio:.2f}")
print(f"Sortino Ratio: {sortino_ratio:.2f}")
print(f"95% VaR (daily): {var_95:.2%}")
print(f"95% CVaR (daily): {cvar_95:.2%}")
print(f"Avg Annual Hedge Cost: {avg_annual_hedge_cost:.2%}")
print("\n⚠️  Note: All metrics calculated on test period only to avoid overfitting bias")
```

---

**Step 4.2: Benchmark Comparisons (Test Period Only)**

**CRITICAL: All benchmarks evaluated on same test period (2021-2024)**

```python
# ============================================
# BENCHMARK 1: Buy-and-hold SPX (no hedging)
# ============================================
# Filter for test period only
bh_returns = df_secprd[(df_secprd['date'] >= test_start) & (df_secprd['date'] <= test_end)]['return']
bh_cumulative = (1 + bh_returns).prod() - 1
bh_annualized = (1 + bh_cumulative) ** (1 / years) - 1
bh_vol = bh_returns.std() * np.sqrt(252)
bh_sharpe = (bh_annualized - 0.02) / bh_vol
bh_max_dd = ((1 + bh_returns).cumprod() / (1 + bh_returns).cumprod().cummax() - 1).min()

# Benchmark 2: Naive VIX rule (buy 25Δ puts when VIX > 25)
naive_portfolio = simulate_naive_strategy(df_secprd, vix, threshold=25)
naive_sharpe = calculate_sharpe(naive_portfolio)

# Benchmark 3: Static hedge (always hold 10Δ puts)
static_hedge_portfolio = simulate_static_hedge(df_secprd, df_opprcd, delta=10)
static_sharpe = calculate_sharpe(static_hedge_portfolio)

# Comparison table
comparison = pd.DataFrame({
    'Strategy': ['ML + Optimization', 'Buy-and-Hold', 'Naive VIX Rule', 'Static Hedge'],
    'Ann. Return': [annualized_return, bh_annualized, naive_portfolio['ann_return'], static_hedge_portfolio['ann_return']],
    'Volatility': [annualized_vol, bh_vol, naive_portfolio['volatility'], static_hedge_portfolio['volatility']],
    'Sharpe Ratio': [sharpe_ratio, bh_sharpe, naive_sharpe, static_sharpe],
    'Max Drawdown': [max_drawdown, bh_max_dd, naive_portfolio['max_dd'], static_hedge_portfolio['max_dd']],
    'Avg Hedge Cost': [avg_annual_hedge_cost, 0, naive_portfolio['hedge_cost'], static_hedge_portfolio['hedge_cost']]
})

print("\n========== STRATEGY COMPARISON (TEST PERIOD 2021-2024) ==========")
print(comparison.to_string(index=False))
print("\n⚠️  Note: All strategies evaluated on identical test period for fair comparison")
```

---

### 7.3 Crisis Period Analysis (Test Period Only)

Evaluate strategy performance during market stress periods **that occur in test period (2021-2024)**:

```python
# Note: Only include crises within test period (2021-2024)
# Earlier crises (2011, 2015, 2018, 2020) were in training period
crisis_periods = {
    '2022 Inflation Shock': ('2022-01-03', '2022-06-30'),
    '2022 Q4 Selloff': ('2022-10-01', '2022-10-31'),
    '2023 Banking Crisis (SVB)': ('2023-03-08', '2023-03-31'),
    '2024 Japan Carry Unwind': ('2024-08-01', '2024-08-15'),  # If applicable
}

crisis_results = []
for crisis_name, (start, end) in crisis_periods.items():
    crisis_portfolio_ret = portfolio_df[(portfolio_df.index >= start) & (portfolio_df.index <= end)]['portfolio_return'].sum()
    crisis_bh_ret = df_secprd[(df_secprd['date'] >= start) & (df_secprd['date'] <= end)]['return'].sum()
    
    outperformance = crisis_portfolio_ret - crisis_bh_ret
    
    crisis_results.append({
        'Crisis': crisis_name,
        'Strategy Return': crisis_portfolio_ret,
        'Buy-and-Hold Return': crisis_bh_ret,
        'Outperformance': outperformance
    })

crisis_df = pd.DataFrame(crisis_results)
print("\n========== CRISIS PERFORMANCE ==========")
print(crisis_df.to_string(index=False))
```

---

## 8. Weekly Implementation Schedule

### Week 1: Data Engineering & Feature Construction (Nov 6-12)

#### Day 1 (Monday): Project Setup & Data Loading
- [x] **Task 1.1:** Set up project repository structure
  - Create folders: `data/`, `notebooks/`, `functions/`, `outputs/`, `lecture notes/`
  - Initialize Git repository
  - Setup `02_data_loading.ipynb` to explore relevant tables from OptionMetrics and CBOE
  - Create `requirements.txt` with dependencies
  
- [ ] **Task 1.2:** Test data loader functions
  - Verify all 7 SQL migration files work
  - Load small date ranges (2020-2023) for SPX
  - Check for missing data / NaN values
  - **Deliverable:** `02_data_loading.ipynb` with sample data

#### Day 2 (Tuesday): IV Surface Feature Engineering (F1-F6)
- [ ] **Task 1.3:** Load `volsurf` data for SPX (2010-2024)
  - Filter for specific maturities: 30d, 60d, 90d
  - Filter for specific deltas: -50Δ to +50Δ
  
- [ ] **Task 1.4:** Calculate IV surface features
  - F1: `iv_atm_30d` (ATM 30-day IV)
  - F2: `iv_term_slope` (90d - 30d)
  - F3: `put_skew_25d` (25Δ put - ATM)
  - F4: `call_skew_25d` (ATM - 25Δ call)
  - F5: `skew_asymmetry` (put skew - call skew)
  - F6: `atm_iv_change_5d` (5-day momentum)
  - **Deliverable:** `calculate_iv_surface_features()` function
  
- [ ] **Task 1.5:** Validate features
  - Check summary statistics (mean, std, min, max)
  - Plot time series for sanity check
  - Identify outliers

#### Day 3 (Wednesday): Historical Vol & Microstructure Features (F7-F16)
- [ ] **Task 1.6:** Load `secprd` data for SPX
  - Calculate log returns
  - Calculate OHLC-based measures
  
- [ ] **Task 1.7:** Historical volatility features (6 features)
  - F7: `realized_vol_30d` (from 5-min intraday data)
  - F8: `bipower_variation_30d` (from 5-min intraday data)
  - F9: `jump_variation_30d` (from 5-min intraday data)
  - F10: `vol_risk_premium` (IV - RV spread)
  - F11: `vol_of_vol` (vol-of-realized-vol)
  - F12: `parkinson_vol_30d` (OHLC-based)
  - **Deliverable:** `calculate_historical_vol_features()` function
  
- [ ] **Task 1.8:** Load `opvold` data
  
- [ ] **Task 1.9:** Microstructure features (Part 1)
  - F13: `put_call_volume_ratio`
  - F14: `put_call_oi_ratio`
  - **Deliverable:** Partial microstructure function

#### Day 4 (Thursday): Complete Microstructure & External Features (F15-F19)
- [ ] **Task 1.10:** Load `opprcd` data (may be large, sample if needed)
  
- [ ] **Task 1.11:** Microstructure features (Part 2)
  - F15: `atm_put_bid_ask_spread`
  - F16: `otm_put_volume_surge`
  - **Deliverable:** Complete `calculate_microstructure_features()` function (4 features total)
  
- [ ] **Task 1.12:** Download external data
  - VIX from CBOE or Yahoo Finance
  - 3-month T-bill rates from FRED (for risk-free rate / cash return)
  
- [ ] **Task 1.13:** External features (F18)
  - F18: `vix_level`

#### Day 5 (Friday): Price Features & Target Variable Construction (F19-F20)
- [ ] **Task 1.14:** Price dynamics features
  - F19: `spx_return_20d`
  - F20: `spx_max_drawdown_30d` (CRITICAL for constraint monitoring)
  - **Deliverable:** `calculate_price_features()` function
  
- [ ] **Task 1.15:** Create target variables
  - Target A: 30-day forward realized volatility
  - Target B: Same (for quantile regression)
  - Target C: Tail event binary label (vol > 25% OR drawdown > 7% OR 1-day < -3%)
  - Target D: Volatility risk premium (IV - RV, forward)
  - **Deliverable:** `create_target_variables()` function
  
- [ ] **Task 1.16:** Merge all features into master dataset
  - Align dates across all data sources
  - Handle missing values (forward fill, interpolation)
  - Save to `features_master.parquet`
  - **Deliverable:** Master feature matrix (N samples × 18 features + 4 targets)

#### Weekend (Saturday-Sunday): Review & Catch-Up
- [ ] **Task 1.17:** Exploratory Data Analysis (EDA)
  - Feature distributions (histograms)
  - Correlation matrix heatmap
  - Time series plots for each feature
  - **Deliverable:** `02_EDA.ipynb`
  
- [ ] **Task 1.18:** Data quality checks
  - Check for multicollinearity (VIF)
  - Identify features with low variance
  - Document any data issues in `DATA_QUALITY_REPORT.md`

---

### Week 2: Machine Learning Model Development (Nov 13-19)

**⚠️ PRIORITY: Focus on Models A & C first. Only proceed to Models B & D if ahead of schedule.**

#### Day 6 (Monday): Model A - Realized Vol Forecaster 🎯 **[CORE]**
- [ ] **Task 2.1:** Train/test split setup
  - **Training period:** 2010-2020 (11 years) - for model development
  - **Test period:** 2021-2024 (4 years) - for evaluation only
  - Define 5-fold walk-forward CV **within training period** for hyperparameter tuning
  - **Critical:** Never use test data for model selection
  
- [ ] **Task 2.2:** Baseline model (simple linear regression)
  - Train on training period (2010-2020)
  - Validate using 5-fold walk-forward CV within training period
  - Evaluate RMSE, MAE, R² on CV folds (not test data yet!)
  
- [ ] **Task 2.3:** XGBoost regression model
  - Hyperparameter tuning (grid search or Optuna)
  - Tune: max_depth, learning_rate, n_estimators, subsample
  - **Deliverable:** Trained Model A with best hyperparameters

#### Day 7 (Tuesday): Model C - Tail Risk Classifier 🎯 **[CORE]**
- [ ] **Task 2.4:** Address class imbalance
  - Calculate class distribution (expect ~15-20% tail events)
  - Apply SMOTE or adjust class weights
  
- [ ] **Task 2.5:** Train Random Forest classifier
  - Hyperparameter tuning: n_estimators, max_depth, min_samples_split
  - Evaluate: ROC-AUC, Precision-Recall curve, F1 score
  
- [ ] **Task 2.6:** Probability calibration
  - Apply Platt scaling or isotonic regression
  - Verify calibration curve (reliability diagram)
  - **Deliverable:** Calibrated Model C

#### Day 8 (Wednesday): Core Model Validation & Integration
- [ ] **Task 2.7:** Walk-forward validation for Models A & C
  - **Lock hyperparameters** from CV tuning on training period
  - Simulate real-time predictions on **test period only (2021-2024)**
  - Generate true out-of-sample predictions for each month (~48 months)
  - Save predictions to `model_predictions_test.csv`
  - **Deliverable:** Prediction files for both models
  
- [ ] **Task 2.8:** Feature importance analysis (CORE MODELS)
  - SHAP analysis for Model A (all 18 features)
  - Feature importance from Model C (Random Forest)
  - **Deliverable:** `03_ML_Models.ipynb` with diagnostics

#### Day 9 (Thursday): **DECISION POINT** - Proceed to Enhancement Models?

**✅ IF Models A & C are complete and working well:**
- [ ] **Task 2.9:** Model D - VRP Forecaster ⭐ **[OPTIONAL]**
  - Train Lasso regression for VRP
  - Alpha tuning via cross-validation
  - Identify most important features (Lasso shrinkage)
  - **Deliverable:** Trained Model D

**❌ IF behind schedule:** Skip to Week 3 optimization

#### Day 10 (Friday): Enhancement Models (Optional)

**✅ IF Model D complete and time permits:**
- [ ] **Task 2.10:** Model B - Uncertainty Quantification ⭐ **[OPTIONAL]**
  - Train XGBoost for 10th, 50th, 90th percentiles
  - Use `objective='reg:quantileerror'` in XGBoost
  - Validate prediction intervals
  - **Deliverable:** Trained Model B (3 quantile models)

**❌ IF behind schedule:** Polish Models A & C, prepare for Week 3

#### Weekend (Saturday-Sunday): Buffer & Polish
- [ ] **Task 2.11:** Documentation
  - Complete model documentation
  - Feature importance report
  - Prepare for optimization integration
  
- [ ] **Task 2.12:** Code cleanup
  - Refactor model training code
  - Add unit tests
  - **Deliverable:** Clean, documented model pipeline

---

### Week 3: Optimization & Backtesting (Nov 20-26)

#### Day 11 (Monday): Optimization Problem Setup
- [ ] **Task 3.1:** Install optimization library
  - `pip install cvxpy` (if not already)
  - Test with simple QP problem
  
- [ ] **Task 3.2:** Define optimization problem in code
  - Translate mathematical formulation (Section 6) to Python
  - Create `portfolio_optimizer.py` module
  - **Deliverable:** `solve_optimization()` function skeleton

#### Day 12 (Tuesday): Optimization Implementation
- [ ] **Task 3.3:** Implement objective function
  - Expected return calculation
  - Variance with uncertainty penalty
  - CVaR approximation
  
- [ ] **Task 3.4:** Implement constraints (C1-C6)
  - Portfolio weight bounds
  - Max drawdown (approximate)
  - Hedge budget
  - VaR limit
  - Turnover limit
  
- [ ] **Task 3.5:** Test optimizer on single date
  - Pick a date (e.g., Jan 2020, pre-COVID)
  - Provide ML forecasts manually
  - Verify optimizer produces feasible solution
  - **Deliverable:** Working optimizer for single period

#### Day 13 (Wednesday): Discrete Variable Handling
- [ ] **Task 3.6:** Implement continuous relaxation
  - Solve with continuous delta/maturity
  - Round to nearest discrete value
  
- [ ] **Task 3.7:** Implement grid search fallback
  - Iterate over 5 strikes × 3 maturities
  - Select best objective value
  
- [ ] **Task 3.8:** Compare approaches
  - Does rounding introduce large errors?
  - Document which approach to use
  - **Deliverable:** Robust optimizer handling discrete vars

#### Day 14 (Thursday): Backtesting Framework Setup
- [ ] **Task 3.9:** Create `backtest.py` module
  - Initialize portfolio (starting value, weights)
  - Define rebalancing dates (monthly)
  
- [ ] **Task 3.10:** Implement daily P&L calculation
  - Equity return contribution (weight × daily return)
  - Cash return contribution ((1-weight) × rf_rate/252)
  - Put option P&L (mark-to-market or payoff at expiry)
  - **Deliverable:** `calculate_daily_pnl()` function

#### Day 15 (Friday): Run Full Backtest
- [ ] **Task 3.11:** Execute backtesting loop on **test period (2021-2024)**
  - For each month in test period (~48 iterations):
    1. Train ML models on expanding window (starting from 11 years)
    2. Use **locked hyperparameters** from training period
    3. Generate predictions
    4. Solve optimization
    5. Execute trades (log transactions)
    6. Calculate returns until next rebalance
  - **Warning:** This may take 2-4 hours to run (48 months × model retraining)
  - Consider caching models or parallelizing across months
  - **Critical:** Only evaluate performance on test period
  
- [ ] **Task 3.12:** Save backtest results
  - `portfolio_history.csv` (daily returns, weights, portfolio value)
  - `transactions_log.csv` (monthly rebalancing decisions)
  - **Deliverable:** Complete backtest results

#### Weekend (Saturday-Sunday): Benchmark Strategies
- [ ] **Task 3.13:** Implement benchmarks
  - Benchmark 1: Buy-and-hold SPX
  - Benchmark 2: Naive VIX rule (buy 25Δ puts when VIX > 25)
  - Benchmark 3: Static hedge (always hold 10Δ puts)
  
- [ ] **Task 3.14:** Calculate performance metrics for all strategies
  - Annualized return, volatility, Sharpe, Sortino
  - Max drawdown, Calmar ratio
  - VaR, CVaR
  - Avg hedging cost
  - **Deliverable:** `04_Backtest_Results.ipynb`

---

### Week 4: Analysis, Report Writing, Presentation (Nov 27 - Dec 3)

#### Day 16 (Monday): Performance Analysis
- [ ] **Task 4.1:** Generate performance comparison table
  - ML+Opt vs all benchmarks
  - Statistical significance tests (t-test for Sharpe difference)
  
- [ ] **Task 4.2:** Crisis period analysis
  - Performance during 2011, 2015, 2018, 2020, 2022 events
  - Calculate outperformance vs buy-and-hold
  - **Deliverable:** Crisis performance table

#### Day 17 (Tuesday): Visualization & Figures for Report
- [ ] **Task 4.3:** Create key figures
  - Figure 1: Cumulative return chart (all strategies)
  - Figure 2: Drawdown chart over time
  - Figure 3: Feature importance (SHAP)
  - Figure 4: Dynamic hedge ratio over time
  - Figure 5: Strike/maturity selection heatmap
  - Figure 6: Portfolio allocation over time (stacked area chart)
  
- [ ] **Task 4.4:** Polish visualizations
  - Consistent styling (colors, fonts)
  - Add annotations for crisis periods
  - **Deliverable:** High-quality figures for report (PDF or PNG)

#### Day 18 (Wednesday): Report Writing (Part 1)
- [ ] **Task 4.5:** Executive Summary (1 page)
  - Summarize research question, methodology, key findings
  
- [ ] **Task 4.6:** Introduction & Motivation (2 pages)
  - Business context (pension fund narrative)
  - Problem statement
  - Why this matters
  
- [ ] **Task 4.7:** Methodology (4 pages)
  - Stage 1: ML models (concise descriptions)
  - Stage 2: Optimization framework
  - Backtesting approach
  - **Tip:** Use bullet points, equations, and figures to save space

#### Day 19 (Thursday): Report Writing (Part 2)
- [ ] **Task 4.8:** Results (2 pages)
  - Performance comparison table
  - Feature importance findings
  - Crisis performance analysis
  - Answer sub-research questions (from Section 2)
  
- [ ] **Task 4.9:** Discussion & Implications (1 page)
  - What worked? What didn't?
  - Practical implications for pension funds
  - Limitations of the approach
  
- [ ] **Task 4.10:** Conclusion (0.5 pages)
  - Summary of contributions
  - Future work

#### Day 20 (Friday): Report Finalization & Presentation Prep
- [ ] **Task 4.11:** Report polishing
  - Proofread for typos, grammar
  - Verify all citations (APA or similar)
  - Check notation consistency
  - Add figure/table captions with technical details
  - Page limit check (≤10 pages)
  - **Deliverable:** Final report PDF
  
- [ ] **Task 4.12:** Create presentation slides (10 minutes)
  - Slide 1: Title, team members
  - Slide 2: Research question & motivation
  - Slide 3: Methodology overview (2-stage framework diagram)
  - Slide 4: Feature engineering (table of 18 features, highlight fitted β factors)
  - Slide 5: ML models results
  - Slide 6: Optimization framework
  - Slide 7: Backtest performance (cumulative return chart)
  - Slide 8: Performance comparison table
  - Slide 9: Crisis performance
  - Slide 10: Conclusions & implications
  - **Deliverable:** Presentation slides (PDF or PowerPoint)

#### Weekend (Saturday-Sunday): Code Documentation & Final Checks
- [ ] **Task 4.13:** Code documentation
  - Add docstrings to all functions
  - Create `README.md` with instructions to reproduce results
  - Organize code into modules: `data_loader.py`, `feature_engineering.py`, `ml_models.py`, `optimizer.py`, `backtest.py`
  
- [ ] **Task 4.14:** Reproducibility check
  - Run entire pipeline from scratch on team member's machine
  - Verify results match
  - **Deliverable:** Clean, documented codebase
  
- [ ] **Task 4.15:** Submission preparation
  - Zip all code, data (if small), report, presentation
  - Email to professor before Dec 3, 23:59
  - **Deliverable:** Final submission package

---

## 9. Evaluation Metrics & Benchmarks

### 9.1 Primary Evaluation Metrics

| Metric | Formula | Target | Why It Matters |
|--------|---------|--------|----------------|
| **Annualized Return** | \((1 + R_{total})^{1/T} - 1\) | > 8% | Competitive with equity returns |
| **Sharpe Ratio** | \(\frac{\mu - r_f}{\sigma}\) | > 0.80 | Risk-adjusted performance |
| **Maximum Drawdown** | \(\min_{t} \frac{V_t - \max_{\tau \leq t} V_{\tau}}{\max_{\tau \leq t} V_{\tau}}\) | < 15% | Capital preservation (constraint) |
| **Sortino Ratio** | \(\frac{\mu - r_f}{\sigma_{downside}}\) | > 1.0 | Penalizes only downside vol |
| **Calmar Ratio** | \(\frac{\mu}{|\text{Max DD}|}\) | > 0.60 | Return per unit of max loss |

### 9.2 Risk Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| **95% VaR (daily)** | < 2.5% | Maximum 1-day loss at 95% confidence |
| **95% CVaR (daily)** | < 3.5% | Average loss beyond VaR |
| **Downside Deviation** | < 12% ann. | Volatility of negative returns only |
| **Tail Ratio** | > 0.80 | Ratio of 95th to 5th percentile returns |

### 9.3 Cost Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| **Avg Annual Hedge Cost** | < 2% | Total put premium / portfolio value |
| **Transaction Costs** | < 0.5% | Rebalancing costs (turnover × bps) |
| **Cost per Unit Protection** | Minimize | Hedge cost / reduction in max drawdown |

### 9.4 Benchmark Strategies

#### Benchmark 1: Passive Buy-and-Hold (S&P 500)
- **Description:** 100% SPX, no hedging, no rebalancing
- **Purpose:** Represents doing nothing; baseline return
- **Expected:** Highest return, highest drawdown, Sharpe ~0.60

#### Benchmark 2: Naive VIX Rule
- **Description:** Buy 25Δ puts when VIX > 25; otherwise 100% SPX
- **Purpose:** Simple rule-based hedging
- **Expected:** Moderate improvement, but late timing

#### Benchmark 3: Static Protective Hedge
- **Description:** 90% SPX + always hold 10Δ puts (rolled monthly)
- **Purpose:** Constant protection regardless of regime
- **Expected:** Lower return (hedge drag), lower drawdown

### 9.5 Success Criteria

**IMPORTANT: All success criteria evaluated on test period (2021-2024) only**

Our strategy is considered **successful** if (measured on test period):

1. **Sharpe Ratio ≥ 15% better than buy-and-hold**
   - Example: If buy-and-hold Sharpe = 0.60, ours must be ≥ 0.69
   
2. **Max Drawdown ≤ 12%** (well within 15% constraint)
   
3. **Outperforms in at least 2 out of 3 crisis periods in test period**
   - 2022 Inflation Shock, 2023 Banking Crisis, 2024 events (if applicable)
   
4. **Annualized hedge cost ≤ 1.5%** (below 2% budget)
   
5. **Positive alpha vs naive benchmarks**
   - Higher risk-adjusted returns than static hedge or VIX rule

---

## 10. Expected Deliverables

### 10.1 Written Report (≤10 pages + appendices)

**Required Sections:**
1. **Executive Summary** (0.5 page)
   - One-paragraph project overview
   
2. **Introduction & Motivation** (1.5 pages)
   - Business context (pension fund story)
   - Research question
   - Literature gap (brief)
   
3. **Methodology** (4 pages)
   - ML models (Stage 1): 1.5 pages
   - Optimization framework (Stage 2): 1.5 pages
   - Backtesting approach: 1 page
   
4. **Results** (2.5 pages)
   - Performance metrics table: 0.5 page
   - Feature importance findings: 1 page
   - Crisis analysis: 0.5 page
   - Comparison to benchmarks: 0.5 page
   
5. **Discussion** (1 page)
   - What worked / what didn't
   - Practical implications
   - Limitations
   
6. **Conclusion** (0.5 page)
   - Summary of contributions
   - Future work

**Appendices (no page limit):**
- Appendix A: Extended feature definitions
- Appendix B: Hyperparameter tuning results
- Appendix C: Additional figures (if main text has space constraints)
- Appendix D: Sensitivity analysis (optional)

---

### 10.2 Presentation Slides (10 minutes)

**Slide Outline:**
1. Title + Team Members
2. Research Question & Motivation (pension fund story)
3. Two-Stage Framework Diagram
4. Feature Engineering Summary (table of 18 features with fitted β factors)
5. ML Models & Predictions
6. Optimization Framework (key constraints highlighted)
7. Backtest Performance (cumulative return chart)
8. Performance Comparison Table
9. Crisis Performance Analysis
10. Conclusions & Key Takeaways

**Tips:**
- Use visuals (charts, diagrams) over text
- Practice to stay within 10 minutes
- Anticipate questions about:
  - Why this approach vs simpler alternatives?
  - How sensitive are results to hyperparameters?
  - Real-world implementation challenges?

---

### 10.3 Code Submission

**Required Files:**
```
project_root/
├── data/
│   ├── migrations/           # SQL files (already have)
│   ├── raw/                  # Downloaded external data (VIX, etc.)
│   └── processed/            # features_master.parquet
├── src/
│   ├── data_loader.py        # Functions to load from OptionMetrics
│   ├── feature_engineering.py # All 20 feature calculations (incl. β fitting)
│   ├── ml_models.py          # Train Models A, C (B, D optional)
│   ├── optimizer.py          # Optimization problem solver
│   ├── backtest.py           # Backtesting engine
│   └── utils.py              # Helper functions
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_ML_models.ipynb
│   └── 04_backtest_results.ipynb
├── results/
│   ├── portfolio_history.csv
│   ├── transactions_log.csv
│   ├── model_predictions.csv
│   └── figures/              # All charts/plots
├── report/
│   ├── Final_Report.pdf
│   └── Presentation.pdf
├── requirements.txt
├── README.md                 # Instructions to reproduce
└── PROJECT_METHODOLOGY.md    # This document
```

**Code Quality Requirements:**
- All functions have docstrings
- Type hints for function parameters
- No hard-coded file paths (use `Path` from `pathlib`)
- Reproducible random seeds
- Comments for complex logic

---

## 11. Risk Factors & Contingency Plans

### Potential Issues & Solutions

| Risk | Probability | Mitigation |
|------|-------------|------------|
| **Data quality issues (NaNs, gaps)** | High | Reserve Day 1 for data validation; use forward fill/interpolation |
| **Optimization solver fails** | Medium | Implement grid search fallback; reduce problem size |
| **Backtest too slow (>12 hours)** | Medium | Cache trained models; parallelize monthly loops; use smaller sample (2015-2024) |
| **ML models underperform (low R²)** | Medium | Lower expectations; focus on relative performance vs benchmarks |
| **Feature multicollinearity** | Low | Use Lasso/Ridge; PCA if needed |
| **Discrete optimization intractable** | Low | Continuous relaxation should work; worst case: brute force 15 combinations |

### If Behind Schedule

**Priority 1 (Must Have):**
- Models A & C (vol forecast + tail classifier)
- Basic optimization (continuous variables only, ignore discrete strikes)
- Simple backtest (monthly rebalancing, single benchmark)

**Priority 2 (Should Have):**
- Models B & D (uncertainty + VRP)
- Discrete strike/maturity optimization
- All 3 benchmarks

**Priority 3 (Nice to Have):**
- SHAP analysis
- Sensitivity analysis
- Additional crisis periods

---

## 12. Key References & Resources

### Academic Papers (Course-Related - Primary References)

**From B2_Implied_Volatility Lecture:**
1. **François, P., Galarneau-Vincent, R., Gauthier, G., and Godin, F. (2022):** "Venturing into uncharted territory: An extensible implied volatility surface model." *Journal of Futures Markets*, 42(10):1912-1940.
   - **Relevance:** 5-factor IV surface decomposition used in our feature engineering

2. **François, P., Galarneau-Vincent, R., Gauthier, G., and Godin, F. (2024):** "Joint dynamics for the underlying asset and its implied volatility surface: A new methodology for option risk management." *SSRN*.
   - **Relevance:** JIVR framework inspiring our joint modeling philosophy

**From B2_Aspects_of_Volatility Lecture:**
3. **Barndorff-Nielsen, O.E. and Shephard, N. (2004):** "Power and bipower variation with stochastic volatility and jumps." *Journal of Financial Econometrics*, 2(1):1-37.
   - **Relevance:** Bipower Variation for separating continuous and jump components (Features F8-F9)

4. **Barndorff-Nielsen, O.E. and Shephard, N. (2006):** "Econometrics of testing for jumps in financial economics using bipower variation." *Journal of Econometrics*, 135(1-2):465-501.
   - **Relevance:** Jump detection methodology

5. **Carr, P. and Madan, D. (2001):** "Towards a theory of volatility trading." *Option Pricing, Interest Rates and Risk Management*.
   - **Relevance:** VIX construction and variance swap theory

**From B1_Market_Modeling Lecture:**
6. **Rockafellar, R.T. and Uryasev, S. (2000):** "Optimization of conditional value-at-risk." *Journal of Risk*, 2:21-42.
   - **Relevance:** CVaR as coherent risk measure in our optimization

**From B3_NNets Lecture:**
7. **Bishop, C.M. (2006):** "Pattern Recognition and Machine Learning." *Springer*.
   - **Relevance:** Feed-forward neural networks and backpropagation (discussed as alternative)

### Additional Academic Papers (for Literature Review)
8. **Bollerslev, T., Tauchen, G., and Zhou, H. (2009):** "Expected Stock Returns and Variance Risk Premia." *Review of Financial Studies*, 22(11):4463-4492.

9. **Dew-Becker, I., Giglio, S., Le, A., and Rodriguez, M. (2017):** "The price of variance risk." *Journal of Financial Economics*, 123(2):225-250.

10. **Gu, S., Kelly, B., and Xiu, D. (2020):** "Empirical Asset Pricing via Machine Learning." *Review of Financial Studies*, 33(5):2223-2273.
    - **Relevance:** ML methods for financial prediction

11. **Shwartz-Ziv, R. and Armon, A. (2022):** "Tabular data: Deep learning is not all you need." *Information Fusion*, 81:84-90.
    - **Relevance:** Justification for using XGBoost over neural networks

### Technical Resources
- **CVXPY Documentation:** https://www.cvxpy.org/
- **XGBoost Documentation:** https://xgboost.readthedocs.io/
- **SHAP (SHapley Additive exPlanations):** https://github.com/slundberg/shap
- **OptionMetrics Data Guide:** (via WRDS)
- **Course Material:** Lecture notes B1_Market_Modeling, B2_Aspects_of_Volatility, B2_Implied_Volatility, B3_NNets

---

## 13. Final Checklist Before Submission

- [ ] Report is ≤10 pages (excluding appendices), 12pt font, 2.5cm margins
- [ ] All figures/tables have captions with technical details below them
- [ ] Notation is consistent throughout
- [ ] References formatted correctly (APA or IEEE)
- [ ] Code runs from scratch without errors
- [ ] README.md provides clear reproduction instructions
- [ ] All team members' contributions documented
- [ ] Presentation is exactly 10 minutes (practice with timer)
- [ ] Submitted before Dec 3, 23:59 to genevieve.gauthier@hec.ca

---

## 14. Team Task Assignments (Suggested Division)

### For a Team of 3:

**Member 1: Data & Feature Engineering**
- Weeks 1-2: Lead data loading, feature calculation, EDA
- Week 3: Support backtesting (data pipeline)
- Week 4: Code documentation, reproducibility check

**Member 2: Machine Learning**
- Week 1: Support feature engineering
- Week 2: Lead ML model development, hyperparameter tuning, SHAP analysis
- Weeks 3-4: Integrate ML predictions into backtest, write methodology section

**Member 3: Optimization & Backtesting**
- Weeks 1-2: Research optimization methods, start implementing
- Week 3: Lead optimization + backtesting implementation
- Week 4: Performance analysis, create figures, write results section

**All Members:**
- Week 4: Report writing (divide sections), presentation creation, final review

### For a Team of 4:

Add **Member 4: Benchmarks & Analysis**
- Week 1: Help with data loading
- Weeks 2-3: Implement all benchmark strategies
- Week 4: Crisis performance analysis, sensitivity analysis, discussion section

---

**END OF METHODOLOGY DOCUMENT**

*This document serves as the comprehensive guide for your project. Treat it as a living document—update it as you progress, document decisions, and note any deviations from the plan. Good luck!*

