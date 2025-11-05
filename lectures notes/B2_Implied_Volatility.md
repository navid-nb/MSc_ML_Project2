# Implied Volatility Surfaces - Complete Lecture Notes

## 1. Introduction and Motivation

### 1.1 The Challenge of OTC Derivatives Risk Management

**Context:**

Financial institutions act as counterparties for OTC (over-the-counter) derivative contracts with unusual cash flows. These contracts present several challenges:

- **Illiquidity:** By their nature, these contracts are not actively traded
- **Complexity:** Often have longer maturities and/or non-differentiable payment functions
- **Valuation difficulty:** Not easily priced using standard models

**Key Questions:**

1. Can we mark-to-market such positions consistently with the prices of actively traded options today?
2. Can we measure the risk of such positions?

---

### 1.2 The Implied Volatility Surface Approach

**Core Idea:**

Rather than modeling the underlying asset dynamics directly (standard approach), we model the entire implied volatility surface as a function of moneyness and time-to-maturity.

**Why This Matters:**

- Provides a consistent framework for pricing illiquid derivatives
- Allows for risk measurement of complex option portfolios
- Facilitates extraction of risk-neutral probability distributions
- Enables calculation of "Greeks" for hedging purposes

---

## 2. Data and Preliminary Concepts

### 2.1 Dataset Description

**Source:** OptionMetrics database

**Characteristics:**

- European Call and Put options on the S&P 500 index
- Time period: January 4, 1996 to December 31, 2019
- Total sample: 3,468,515 option quotes spanning 6,040 days

**Data Filters (following Bakshi et al., 1997):**

Options are excluded if they have:
- Time to maturity shorter than 6 days
- Price lower than $3/8, or zero bid price
- In-the-money characteristics (calls with $M < 0$, puts with $M \geq 0$)

---

### 2.2 Implied Volatility Definition

**The Black-Scholes Call Price Formula:**

$$C_{K,\tau} = e^{-r\tau}F_{t,\tau}\left[\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} + \frac{\sigma^2}{2}\tau}{\sigma\sqrt{\tau}}\right) - \frac{K}{F_{t,\tau}}\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} - \frac{\sigma^2}{2}\tau}{\sigma\sqrt{\tau}}\right)\right]$$

where:

- $\Phi$ is the cumulative distribution function of a standard normal random variable
- $F_{t,\tau}$ is the forward price
- $K$ is the strike price
- $\tau$ is time-to-maturity
- $\sigma$ is volatility
- $r$ is the risk-free rate

**Implied Volatility $IV_{K,\tau}$:**

The volatility level that, when plugged into the Black-Scholes formula, matches the observed market price:

$$C^{obs}_{K,\tau} = e^{-r\tau}F_{t,\tau}\left[\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} + \frac{IV^2_{K,\tau}}{2}\tau}{IV_{K,\tau}\sqrt{\tau}}\right) - \frac{K}{F_{t,\tau}}\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} - \frac{IV^2_{K,\tau}}{2}\tau}{IV_{K,\tau}\sqrt{\tau}}\right)\right]$$

**Why Use IV Instead of Prices?**

- **Smooth bijection:** One-to-one relationship between IV and option prices
- **Economically interpretable:** Represents market's view of future volatility
- **Comparable magnitudes:** IV values are of similar order across the entire surface $(K, \tau)$, unlike prices which vary dramatically
- **Industry standard:** Traders quote IVs, not prices

**Important Note:** Using IV is NOT an acknowledgment that the Black-Scholes formula is correct. If it were, IV wouldn't vary with strike $K$ or maturity $\tau$.

---

### 2.3 Moneyness Definition

**Problem with Strike Price:**

The strike price $K$ is not always a good measure of moneyness, especially across different maturities.

**Alternative Moneyness Measure:**

$$M = \frac{1}{\sqrt{\tau}}\log\left(\frac{F_{t,\tau}}{K}\right)$$

where:
- $F_{t,\tau}$ is the forward price for maturity $\tau$
- $\frac{1}{\sqrt{\tau}}$ is a scaling factor to offset the larger strike price range for longer maturities

**Interpretation:**

- **OTM calls:** $M < 0$ (forward price below strike)
- **ATM options:** $M \approx 0$ (forward price near strike)
- **OTM puts:** $M \geq 0$ (forward price above strike)

The scaling by $\frac{1}{\sqrt{\tau}}$ ensures that moneyness is comparable across different maturities.

---

## 3. The Static Model

### 3.1 Model Specification

**The Implied Volatility Surface Model:**

$$\begin{align}
\sigma(M, \tau) &= \underbrace{\beta_1}_{\text{Long-term ATM IV}} + \underbrace{\beta_2 \exp\left(-\sqrt{\tau/T_{conv}}\right)}_{\text{Time-to-maturity slope}} \\
&\quad + \underbrace{\beta_3\left(M\mathbb{1}_{\{M\geq0\}} + \frac{e^{2M} - 1}{e^{2M} + 1}\mathbb{1}_{\{M<0\}}\right)}_{\text{Moneyness slope}} \\
&\quad + \underbrace{\beta_4\left(1 - \exp(-M^2)\right)\log(\tau/T_{max})}_{\text{Smile attenuation}} \\
&\quad + \underbrace{\beta_5\left(1 - \exp(3M)\right)^3\log(\tau/T_{max})\mathbb{1}_{\{M<0\}}}_{\text{Smirk}}
\end{align}$$

**Parameters:**

- $T_{max} = 5$ years: maximum maturity represented by the model
- $T_{conv} = 0.25$ years: location of fast convexity change in IV term structure

**Key Feature:**

The model is linear in the parameters $\beta_1, \ldots, \beta_5$, which makes estimation straightforward.

---

### 3.2 The Five Factors

#### Factor 1: Long-term ATM Level ($\beta_1$)

- Represents the baseline volatility level
- The intercept of the surface
- Dominates the overall level of implied volatility

#### Factor 2: Time-to-Maturity Slope ($\beta_2$)

- Captures the term structure of volatility
- Exponential decay with $\sqrt{\tau}$
- Fast convexity change around $T_{conv} = 0.25$ years (3 months)
- Positive $\beta_2$ means short-term IV is higher than long-term

#### Factor 3: Moneyness Slope ($\beta_3$)

- Captures the slope across strike prices
- Different functional forms for puts ($M \geq 0$) and calls ($M < 0$)
  - For puts: linear in $M$
  - For calls: hyperbolic tangent function $\frac{e^{2M}-1}{e^{2M}+1}$ provides smooth transition
- Positive $\beta_3$ means put IVs are higher than call IVs (typical in equity markets)

#### Factor 4: Smile Attenuation ($\beta_4$)

- Captures how the smile/smirk changes with maturity
- $(1 - \exp(-M^2))$ is symmetric around $M=0$
- Weighted by $\log(\tau/T_{max})$ so effect grows with maturity
- Typically positive: smile becomes more pronounced for longer maturities

#### Factor 5: Smirk ($\beta_5$)

- Captures asymmetry specific to out-of-the-money calls ($M < 0$)
- Only active for $M < 0$ (indicated by $\mathbb{1}_{\{M<0\}}$)
- Cubic function $(1-\exp(3M))^3$ provides strong nonlinearity
- Also weighted by $\log(\tau/T_{max})$
- Captures the pronounced downward slope often seen in equity index options (fear of crashes)

**Economic Interpretation:**

These factors capture well-known empirical features of equity index option markets:

1. **Volatility term structure:** Short-term volatility often differs from long-term
2. **Volatility smile:** IV is higher for deep OTM options
3. **Volatility skew/smirk:** Put options typically have higher IV than call options (fear of market crashes)
4. **Term structure of skew:** The skew pattern changes with maturity

---

### 3.3 Estimation Methodology

**Challenge:**

While the model is linear in parameters, multiple parameter combinations can produce very similar surfaces. This can lead to erratic behavior in the parameter time series.

**Solution: Bayesian-Regularized OLS (OLS++)**

**Standard Linear Model:**

$$Y = X\beta + \epsilon$$

**Augmented System with Priors:**

$$\begin{bmatrix} Y \\ \beta^{prior} \end{bmatrix} = \begin{bmatrix} X \\ R \end{bmatrix}\beta + \begin{bmatrix} \epsilon \\ \delta \end{bmatrix}$$

where:
- $Y$: observed IVs
- $X$: factor values
- $\beta^{prior}$: prior expectations for parameters
- $R$: matrix linking parameters to priors
- $(\epsilon, \delta)$: error vector with covariance matrix $\Omega$

**Generalized Least Squares Estimator:**

$$\hat{\beta} = \left(\begin{bmatrix} X \\ R \end{bmatrix}^{\top}\Omega^{-1}\begin{bmatrix} X \\ R \end{bmatrix}\right)^{-1}\begin{bmatrix} X \\ R \end{bmatrix}^{\top}\Omega^{-1}\begin{bmatrix} Y \\ \beta^{prior} \end{bmatrix}$$

**Prior Construction:**

| Parameter | Prior Mean | Construction |
|-----------|------------|--------------|
| $\beta_1$ (Level) | $ATM_{1y,t}$ | Observed 1-year ATM IV |
| $\beta_2$ (Term slope) | $\frac{ATM_{1y,t} - ATM_{1m,t}}{\exp(-\sqrt{4/12})}$ | From 1-month and 1-year ATM IVs |
| $\beta_3$ (Money slope) | $\beta_{3,t-1}$ | Previous day's estimate |
| $\beta_4$ (Smile atten.) | None | No prior due to interconnectedness |
| $\beta_5$ (Smirk) | $\beta_{5,t-1}$ | Previous day's estimate |

**Benefits of This Approach:**

- Incorporates market information (ATM IVs) directly into estimation
- Provides stability in parameter time series
- Prevents overfitting
- Maintains economic interpretation of factors

**Daily Estimation Process:**

For each trading day $t$:

1. Observe all option prices and compute IVs
2. Construct factor matrix $X$ using moneyness $M$ and maturity $\tau$ for each option
3. Set up priors based on observed ATM IVs and previous day's estimates
4. Solve the augmented least squares problem
5. Obtain $\hat{\beta}_t = (\hat{\beta}_{1,t}, \ldots, \hat{\beta}_{5,t})$

---

### 3.4 Model Performance

**Root Mean Squared Error (RMSE) Comparison:**

The model is compared against three benchmarks:
- **GG:** Goncalves and Guidolin (2006) - semiparametric approach
- **CT:** Chalamandaris and Tsekrekos (2011) - parametric approach
- **Heston (1993):** Stochastic volatility model

**Results by Moneyness:**

| Model | $M \leq -0.1$ (call) | $-0.1 < M \leq 0.1$ | $M \geq 0.1$ (put) |
|-------|---------------------|---------------------|-------------------|
| **Model (5)** | **0.0126** | **0.0083** | **0.0099** |
| CT | 0.0114 | 0.0151 | 0.0366 |
| GG | 0.0203 | 0.0141 | 0.0482 |
| Heston | 0.0140 | 0.0106 | 0.0217 |

**Results by Time-to-Maturity:**

| Model | $\tau \leq 60$ | $60 < \tau \leq 180$ | $\tau \geq 180$ |
|-------|---------------|---------------------|----------------|
| **Model (5)** | **0.0104** | **0.0081** | **0.0112** |
| CT | 0.0347 | 0.0301 | 0.0246 |
| GG | 0.0505 | 0.0241 | 0.0385 |
| Heston | 0.0303 | 0.0133 | 0.0111 |

**Key Observations:**

- The proposed model performs best overall, especially for ATM and OTM puts
- Traditional models like Heston struggle with the moneyness dimension
- The model handles short-term options particularly well

---

### 3.5 Arbitrage-Free Property

**Importance:**

A good IV surface model must not create arbitrage opportunities. Violations include:
- Butterfly spread arbitrage
- Calendar spread arbitrage

**Testing Methodology:**

Following Davis and Hobson (2007), the model is tested for arbitrage using portfolios of butterfly and calendar spreads.

**Results Summary:**

| Maturity & Moneyness | Observed Prices | Fitted Surface |
|---------------------|-----------------|----------------|
| $\tau \leq 60$, $M \leq 0$ | 603 (0.260%) | 36 (0.002%) |
| $\tau \leq 60$, $0 < M \leq 0.3$ | 714 (0.307%) | 0 (0%) |
| $\tau \leq 60$, $M > 0.3$ | 134 (0.038%) | 0 (0%) |
| $60 < \tau \leq 180$, all $M$ | 3,866 (0.314%) | 2 (0%) |
| $\tau > 180$, all $M$ | 14,404 (0.935%) | 0 (0%) |

**Conclusion:**

The fitted surfaces essentially eliminate arbitrage opportunities that exist in the raw observed prices. This is crucial for practical risk management applications.

---

## 4. Applications of the Static Model

### 4.1 Derivatives Pricing

**Basic Principle:**

Within the model framework, option prices are obtained by substituting $\sigma(M, \tau)$ into the Black-Scholes formula.

**Call Option Price:**

$$c(M, \tau) = e^{-r\tau}F_{0,\tau}\left[\Phi(\delta_1(M)) - e^{-\sqrt{\tau}M}\Phi(\delta_2(M))\right]$$

**Put Option Price:**

$$p(M, \tau) = e^{-r\tau}F_{0,\tau}\left[-\Phi(-\delta_1(M)) + e^{-\sqrt{\tau}M}\Phi(-\delta_2(M))\right]$$

where:

$$\delta_1(M) = \frac{M}{\sigma(M,\tau)} + \frac{1}{2}\sigma(M,\tau)\sqrt{\tau}$$

$$\delta_2(M) = \frac{M}{\sigma(M,\tau)} - \frac{1}{2}\sigma(M,\tau)\sqrt{\tau}$$

**Application:**

This allows pricing of:
- Illiquid options with unusual strikes or maturities
- OTC derivatives with complex payoffs
- Exotic options that can be decomposed into vanilla options

---

### 4.2 Risk-Neutral Density Extraction

**Breeden-Litzenberger Formula:**

For a non-smooth payoff function $f$:

$$\mathbb{E}^{\mathbb{Q}}\left[e^{-\int_t^{t+\tau} r_u \, du}f(S_\tau)\right] = \int_0^{\infty} e^{-\int_t^{t+\tau} r_u \, du}f(s)g_\tau(s)\,ds$$

where $g_\tau$ is the risk-neutral density function.

**Extracting the Density:**

$$g_\tau(K) = e^{r\tau}\frac{\partial^2 C(K,\tau)}{\partial K^2}, \quad K > 0$$

**Within Model (5) Framework:**

$$e^{r\tau}\frac{\partial^2 c}{\partial K^2} = \frac{F_{0,\tau}}{K^2}\varphi(\delta_1)\left(\frac{1}{\sqrt{\tau}}\frac{\partial\delta_1}{\partial M} - \frac{1}{\sqrt{\tau}}\delta_1\frac{\partial\delta_1}{\partial M}\frac{\partial\sigma}{\partial M} + \frac{1}{\sqrt{\tau}}\frac{\partial^2\sigma}{\partial M^2}\right)$$

where $\varphi$ is the standard normal density function.

**Advantages:**

- Model (5) allows completion of distribution tails not observable in market quotes
- Provides smooth integration over a continuum of strikes
- Enables computation of risk-neutral moments and probabilities

**Applications:**

- Pricing path-dependent options
- Computing risk-neutral probabilities of market events
- Calculating expected shortfall and other risk measures
- Stress testing and scenario analysis

---

### 4.3 Option Greeks for Hedging

**Motivation:**

The smooth IV surface allows computation of sensitivities ("Greeks") for risk management.

**Key Greeks:**

**Delta (sensitivity to underlying price):**

$$\Delta = \frac{\partial c}{\partial S} = e^{-q\tau}\left[\Phi(\delta_1) + \varphi(\delta_1)\frac{\partial\sigma}{\partial M}\right]$$

**Gamma (convexity in underlying price):**

$$\Gamma = \frac{\partial^2 c}{\partial S^2} = \frac{e^{-q\tau}}{\sqrt{\tau}S_0}\varphi(\delta_1)\left(\frac{\partial\delta_1}{\partial M} - \delta_1\frac{\partial\delta_1}{\partial M}\frac{\partial\sigma}{\partial M} + \frac{\partial^2\sigma}{\partial M^2}\right)$$

**Vega (sensitivity to volatility):**

$$\vartheta = \frac{\partial c}{\partial V} = \frac{\partial c}{\partial\sigma} = e^{-r\tau}F_{0,\tau}\varphi(\delta_1)\sqrt{\tau}$$

**Key Features:**

- These Greeks do NOT depend on assumptions about underlying asset dynamics
- Particularly useful for illiquid options (OTC transactions)
- Enable smile-consistent hedging strategies
- More accurate than traditional Black-Scholes Greeks

**Practical Use:**

For an option portfolio with value $V$:
- **$\Delta$-hedging:** Adjust underlying position to neutralize first-order price risk
- **$\Gamma$-hedging:** Use options to neutralize convexity risk
- **Vega-hedging:** Use options to neutralize volatility risk

---

## 5. The Dynamic Model

### 5.1 Motivation and Framework

**The JIVR Model:**

JIVR = **J**oint dynamics of returns and **I**mplied **V**olatility surface

**Core Idea:**

Instead of the standard approach (model returns → derive option prices), we:
1. Model returns AND the five IV surface factors jointly
2. Use forward-looking information from options markets
3. Forecast entire portfolio distributions

**Key Innovation:**

The model incorporates the 1-month ATM IV directly into the return process variance, creating a link between forward-looking and realized volatility.

---

### 5.2 Log-Returns Dynamics

**The Return Process:**

$$Y_{t+1} = \underbrace{r_t - q_t + \lambda h_{t+1,Y}\Delta}_{\text{Equity risk premium}} - \underbrace{\psi(\sqrt{h_{t+1,Y}\Delta})}_{\text{Convexity correction}} + \sqrt{h_{t+1,Y}\Delta}\epsilon_{t+1,Y}$$

where:
- $Y_{t+1} = \log(S_{t+1}/S_t)$ is the log-return
- $\Delta = 1/252$ is the daily time step
- $r_t$ is the risk-free rate
- $q_t$ is the dividend yield
- $\lambda$ is the equity risk premium parameter
- $\epsilon_{t,Y}$ is a standardized NIG (Normal Inverse Gaussian) innovation

**Annualized Variance Process:**

$$h_{t+1,Y} = V_t + \kappa_Y(h_{t,Y} - V_t) + a_Y h_{t,Y}\left(\epsilon^2_{t,Y} - 1 - 2\gamma_Y\epsilon_{t,Y}\right)$$

where:
- $\kappa_Y$ controls mean reversion speed
- $a_Y$ controls variance-of-variance
- $\gamma_Y$ captures the leverage effect (negative correlation between returns and volatility changes)

**Forward-Looking Volatility Anchor:**

$$\sqrt{V_t} = \omega_Y \sigma\left(M=0, \tau=\frac{1}{12}, \beta_t\right)$$

This is the 1-month ATM implied volatility, which anchors the variance process.

**Key Feature:**

The variance process $h_{t,Y}$ mean-reverts to $V_t$, which itself varies with the IV surface. This creates a bridge between option-implied and realized volatility.

---

### 5.3 Long-Term ATM Level Dynamics

**Factor $\beta_1$ (Long-term level):**

$$\beta_{t+1,1} = \alpha_1 + \sum_{j=1}^5 \theta_{1,j}\beta_{t,j} + \sqrt{h_{t+1,1}\Delta}\epsilon_{t+1,1}$$

**Variance Process:**

$$h_{t+1,1} = U_t + \kappa_1(h_{t,1} - U_t) + a_1 h_{t,1}\left(\epsilon^2_{t,1} - 1 - 2\gamma_1\epsilon_{t,1}\right)$$

**Volatility-of-Volatility Anchor:**

$$\sqrt{U_t} = \omega_1 \sigma\left(0, \frac{1}{12}, \beta_t\right)$$

**Interpretation:**

- $\beta_1$ follows a VAR process with NGARCH-type variance
- Its variance is also anchored to the 1-month ATM IV
- This ensures consistency between the level factor and option market expectations
- Similar to Carr and Wu (2016): volatility of volatility is proportional to volatility level

---

### 5.4 Other Surface Factor Dynamics

**For factors $i = 2, 3, 4, 5$:**

$$\beta_{t+1,i} = \alpha_i + \sum_{j=1}^5 \theta_{i,j}\beta_{t,j} + \nu\beta_{t-1,2}\mathbb{1}_{\{i=2\}} + \sqrt{h_{t+1,i}\Delta}\epsilon_{t+1,i}$$

**Variance Process:**

$$h_{t+1,i} = \sigma^2_i + \kappa_i(h_{t,i} - \sigma^2_i) + a_i h_{t,i}\left(\epsilon^2_{t,i} - 1 - 2\gamma_i\epsilon_{t,i}\right)$$

**Key Features:**

- VAR structure captures interdependencies between factors
- NGARCH variance with leverage effect
- Constant unconditional variance $\sigma^2_i$ (no forward-looking anchor for these factors)
- AR(2) component for $\beta_2$ (term structure slope) to capture persistence

---

### 5.5 Innovation Structure

**Distribution:**

All innovations $\{\epsilon_{t,Y}, \epsilon_{t,1}, \ldots, \epsilon_{t,5}\}$ follow standardized NIG distributions.

**Normal Inverse Gaussian (NIG) Distribution:**

- More flexible than normal distribution
- Captures fat tails and skewness
- Standardized to have mean 0 and variance 1

**Dependence Structure:**

Innovations are linked via a Gaussian copula.

**Estimated Correlation Matrix:**

|  | (1) Returns | (2) Level | (3) Term slope | (4) Money slope | (5) Smile atten. | (6) Smirk |
|---|------------|-----------|----------------|-----------------|------------------|-----------|
| (1) Returns | 1.00 |  |  |  |  |  |
| (2) Level | -0.55 | 1.00 |  |  |  |  |
| (3) Term slope | -0.69 | 0.14 | 1.00 |  |  |  |
| (4) Money slope | 0.03 | -0.03 | -0.01 | 1.00 |  |  |
| (5) Smile atten. | -0.22 | 0.25 | 0.12 | 0.28 | 1.00 |  |
| (6) Smirk | -0.34 | 0.17 | 0.37 | 0.13 | -0.05 | 1.00 |

**Key Observations:**

- Strong negative correlation between returns and volatility level (-0.55): volatility increases when market drops
- Strong negative correlation between returns and term slope (-0.69): term structure steepens during market stress
- Positive correlation between term slope and smirk (0.37): both capture fear of market declines

---

### 5.6 Estimation

**Procedure:**

1. **Marginal estimation:** Estimate each univariate process separately using maximum likelihood
2. **Copula estimation:** Estimate correlation matrix from standardized residuals

**Goodness-of-Fit:**

Cramér-von Mises test p-values:

| Process | p-value |
|---------|---------|
| S&P 500 returns | 29.4% |
| Level ($\beta_1$) | 65.3% |
| Term slope ($\beta_2$) | 85.2% |
| Money slope ($\beta_3$) | 58.1% |
| Smile atten. ($\beta_4$) | 65.6% |
| Smirk ($\beta_5$) | 30.8% |

All p-values are reasonably high, indicating good model fit.

**Comparison with Nested Models:**

Out-of-sample log-likelihood (higher is better):

| Model Component | Total joint LL |
|-----------------|----------------|
| BS AR(1) | 75,785 |
| Gaussian GARCH | 81,452 |
| Gaussian NGARCH | 81,713 |
| NIG NGARCH | 82,748 |
| **JIVR (Full Model)** | **85,873** |

The full JIVR model with copula significantly outperforms simpler alternatives.

---

## 6. Applications of the Dynamic Model

### 6.1 Forecasting Option Portfolio Returns

**Methodology:**

1. **Parameter estimation:** For each year $N = 2007, \ldots, 2020$, estimate model using data from 1996 to $N-1$
2. **Joint simulation:** For each day $t$ in year $N$, simulate:
   - Log-returns: $Y_{t+1}, \ldots, Y_{t+d}$
   - IV surface factors: $\beta_{t+1}, \ldots, \beta_{t+d}$ over horizon of $d$ days
3. **Portfolio pricing:** For each simulation path, price the option portfolio at $t+d$ using:
   - New underlying price: $S_{t+d} = S_t \exp(\sum_{i=1}^d Y_{t+i})$
   - New IV surface: $\sigma(M, \tau, \beta_{t+d})$
4. **Return distribution:** Compute portfolio returns across all simulations
5. **Risk measurement:** Calculate VaR, CVaR, etc. from empirical distribution

**Portfolio Types Tested:**

- **Straddles:** Long call + long put at same strike (moneyness $M$)
  - Benefits from volatility increases
  - Loses value from time decay

- **Strangles:** Long OTM call + long OTM put
  - Cheaper than straddles
  - Benefits from large moves in either direction

**Time-to-Maturity:** 1 month, 3 months, 6 months

---

### 6.2 VaR Coverage Tests

**Value-at-Risk (VaR):**

The loss level that will not be exceeded with probability $\alpha$:

$$\text{VaR}_{\alpha} = -\inf\{x : P(\text{Return} \leq x) \geq \alpha\}$$

**Coverage Test:**

Does the realized proportion of breaches match the theoretical level $\alpha$?

**Results for Straddles (1-day and 5-day horizons):**

| Quantile | TmT | Breaches (1-day) | p-value | Breaches (5-day) | p-value |
|----------|-----|------------------|---------|------------------|---------|
| 1% | 1 month | 1.11% | 53.25% | 0.71% | 6.72% |
| 1% | 3 months | 0.79% | 20.30% | 0.74% | 10.05% |
| 1% | 6 months | 0.77% | 14.52% | 1.02% | 89.93% |
| 5% | 1 month | 3.43% | 0% | 2.72% | 0% |
| 5% | 3 months | 2.95% | 0% | 4.11% | 1.28% |
| 5% | 6 months | 3.04% | 0% | 4.34% | 6.63% |

**Interpretation:**

- **1% VaR:** Generally good coverage, especially for longer horizons
- **5% VaR:** Some underestimation (too few breaches), particularly at 1-day horizon
- The model is slightly conservative at extreme quantiles

**Key Insight:**

The JIVR model provides reliable risk measures for option portfolios across different structures and horizons.

---

### 6.3 VIX Distribution Forecasting

**The VIX Index:**

Based on the Carr-Madan formula with $f(F) = -\frac{2}{\tau}\ln\frac{F}{F_{0,\tau}}$:

$$\text{VIX}^2 = \mathbb{E}^{\mathbb{Q}}\left[e^{-r\tau}\left(-\frac{2}{\tau}\ln\frac{S_\tau}{F_{0,\tau}}\right)\right]$$

**Discretized Formula:**

$$\text{VIX}^2 \approx \frac{2}{\tau}\left[\sum_{i=1}^{j-1} \frac{1}{K_i^2}P(K_i, \tau)\frac{\Delta K_i}{2} + \sum_{i=j+1}^{n} \frac{1}{K_i^2}C(K_i, \tau)\frac{\Delta K_i}{2}\right]$$

where:
- Put options used for $K < F_{0,\tau}$
- Call options used for $K > F_{0,\tau}$
- $\Delta K_i = K_{i+1} - K_{i-1}$

**JIVR Forecasting Approach:**

1. Compute current VIX at time $t$ using observed IV surface
2. Simulate forward IV surface: $\sigma(M, \tau, \beta_{t+1})$ using the JIVR dynamics
3. For each simulation, compute implied VIX using the discretized formula
4. Collect simulated VIX values to obtain forecast distribution

**Comparison: Direct VIX Modeling**

Alternative approach: Model VIX directly as a univariate process (AR(1)-NGARCH with NIG innovations).

**Out-of-Sample Performance:**

Log-likelihood comparison (higher is better):

| Year | JIVR | Direct Model | p-value |
|------|------|--------------|---------|
| 2014 | -345.82 | -352.33 | 15.3% |
| 2015 | -438.68 | -430.55 | 89.9% |
| 2016 | -372.52 | -379.62 | 9.5% |
| 2017 | -251.49 | -269.93 | 0.1% |
| 2018 | -426.38 | -445.06 | 0.1% |
| 2019 | -360.65 | -362.01 | 38.7% |
| 2020 | -518.95 | -537.27 | 0.3% |
| **Total** | **-2,714.49** | **-2,776.77** | **0%** |

**Conclusion:**

The JIVR approach significantly outperforms direct VIX modeling, especially during volatile periods (2017, 2018, 2020). The p-value of 0% for the total sample strongly rejects the hypothesis that both models perform equally well.

**Why JIVR Performs Better:**

- Uses information from entire IV surface, not just ATM options
- Captures structural relationships between returns and volatility surface
- Incorporates forward-looking information more comprehensively
- Provides consistent framework across all options, not just VIX

---

## 7. Comprehensive Summary

### 7.1 Static Model: Key Takeaways

**Model:**
- 5-factor parametric model for IV surface
- Factors have clear economic interpretation
- Linear in parameters → easy estimation
- Smooth, arbitrage-free surfaces

**Estimation:**
- Bayesian-regularized OLS for stability
- Daily parameters using ATM IV priors
- Outperforms existing benchmarks

**Applications:**
- Mark-to-market illiquid derivatives
- Extract risk-neutral densities
- Compute smile-consistent Greeks
- Price exotic options

---

### 7.2 Dynamic Model: Key Takeaways

**JIVR Framework:**
- Joint modeling of returns and IV surface factors
- Forward-looking anchors from option markets
- VAR-NGARCH with NIG innovations
- Gaussian copula for dependence

**Key Features:**
- Return variance anchored to 1-month ATM IV
- Level factor variance anchored to IV vol-of-vol
- Captures leverage effect and correlation structure
- Superior out-of-sample performance

**Applications:**
- Forecast option portfolio return distributions
- Reliable VaR estimates
- VIX distribution forecasting
- Risk management for complex portfolios

---

### 7.3 Comparison with Standard Approach

| Aspect | Standard Approach (SOPA) | IV Surface Approach |
|--------|-------------------------|-------------------|
| **Starting point** | Model return dynamics | Model IV surface |
| **Option prices** | Output of model | Input to model |
| **Information used** | Historical returns | Returns + option prices |
| **Forward-looking** | No | Yes (from options) |
| **Calibration** | Complex, unstable | Direct, stable |
| **Applications** | Limited to model assumptions | Model-free Greeks, RND |
| **Illiquid options** | Difficult | Natural extension |

---

### 7.4 Practical Implications

**For Risk Managers:**
- Better VaR/CVaR estimates for option portfolios
- Ability to stress-test entire IV surface
- Consistent mark-to-market for illiquid positions

**For Traders:**
- Smile-consistent hedging strategies
- Identification of relative value opportunities
- Better understanding of volatility surface dynamics

**For Structurers:**
- Pricing exotic options consistently with vanilla market
- Assessment of model risk
- Scenario analysis capabilities

---

## 8. Technical Appendices

### 8.1 The Carr-Madan Formula (Detailed)

**General Statement:**

For a twice-differentiable payoff function $f$, strike level $k$, and maturity $\tau$:

$$\mathbb{E}^{\mathbb{Q}}[e^{-r\tau}f(S_\tau)] = f(k)e^{-r\tau} + f'(k)[C(k,\tau) - P(k,\tau)] + \int_0^k f''(K)P(K,\tau)\,dK + \int_k^{\infty} f''(K)C(K,\tau)\,dK$$

**Setting $k = F_{0,\tau}$:**

Using put-call parity: $C(K,\tau) - P(K,\tau) = S_0 - Ke^{-r\tau}$

At $k = F_{0,\tau} = e^{r\tau}S_0$, the second term vanishes.

**Interpretation:**

- Any European derivative can be statically hedged using a continuum of vanilla options
- No rebalancing needed (static hedge)
- Provides model-free valuation formula

---

### 8.2 Risk-Neutral Density from IV Surface

**Starting from Breeden-Litzenberger:**

$$g_\tau(K) = e^{r\tau}\frac{\partial^2 C(K,\tau)}{\partial K^2}$$

**Within Model (5):**

Using the relationship between $K$ and $M$:

$$M = \frac{1}{\sqrt{\tau}}\log\frac{F_{0,\tau}}{K} \implies \frac{\partial M}{\partial K} = -\frac{1}{K\sqrt{\tau}}$$

Apply chain rule for first and second derivatives to obtain the risk-neutral density.

---

### 8.3 NIG Distribution Properties

**Normal Inverse Gaussian Distribution:**

A random variable $X$ follows $\text{NIG}(\alpha, \beta, \delta, \mu)$ if its density is:

$$f(x) = \frac{\alpha\delta}{\pi}\exp(\delta\sqrt{\alpha^2 - \beta^2} + \beta(x-\mu))\frac{K_1(\alpha\sqrt{\delta^2 + (x-\mu)^2})}{\sqrt{\delta^2 + (x-\mu)^2}}$$

where $K_1$ is the modified Bessel function of the third kind.

**Properties:**

- **Flexible:** Captures skewness and fat tails
- **Parameters:**
  - $\mu$: location
  - $\delta$: scale
  - $\alpha$: tail heaviness
  - $\beta$: asymmetry

- **Mean:** $\mu + \frac{\delta\beta}{\sqrt{\alpha^2-\beta^2}}$
- **Variance:** $\frac{\delta\alpha^2}{(\alpha^2-\beta^2)^{3/2}}$

**Standardized NIG:**

Transform to have mean 0 and variance 1 for use in GARCH models.

---

## 9. References and Further Reading

### Key Papers on Static Models

1. **François, P., Galarneau-Vincent, R., Gauthier, G., and Godin, F. (2022):** "Venturing into uncharted territory: An extensible implied volatility surface model." Journal of Futures Markets, 42(10):1912-1940.
2. **Fengler, M.R. (2006):** "Semiparametric modeling of implied volatility." Springer.
3. **Goncalves, S. and Guidolin, M. (2006):** "Predictable dynamics in the S&P 500 index options implied volatility surface." Journal of Business, 79(3):1591-1635.

### Key Papers on Dynamic Models

4. **François, P., Galarneau-Vincent, R., Gauthier, G., and Godin, F. (2024):** "Joint dynamics for the underlying asset and its implied volatility surface: A new methodology for option risk management." SSRN.
5. **Carr, P. and Wu, L. (2016):** "Analyzing volatility risk and risk premium in option contracts: A new theory." Journal of Financial Economics, 120(1):1-20.
6. **Carr, P. and Wu, L. (2020):** "Option profit and loss attribution and pricing: A new framework." The Journal of Finance, 75(4):2271-2316.

### Foundational Papers

7. **Breeden, D.T. and Litzenberger, R.H. (1978):** "Prices of state-contingent claims implicit in option prices." Journal of Business, 51(4):621-651.
8. **Carr, P. and Madan, D. (2001):** "Towards a theory of volatility trading." Option Pricing, Interest Rates and Risk Management.
9. **Davis, M.H. and Hobson, D.G. (2007):** "The range of traded option prices." Mathematical Finance, 17(1):1-14.

---

**End of Lecture Notes**
