# Implied Volatility Surfaces - Complete Lecture Notes

This lecture explores how we model the entire implied volatility (IV)
surface. This is a powerful alternative to traditional models that just
focus on the underlying asset, allowing us to consistently price and hedge
complex derivatives.

## 1. Introduction and Motivation

### 1.1 The Challenge of OTC Derivatives Risk Management

**Context:**

Financial institutions often sell complex, custom (over-the-counter, or OTC)
derivatives. This is risky for several reasons:

- **Illiquidity:** These custom contracts don't trade on an open market.
- **Complexity:** They often have very long maturities or complex,
  non-standard payoff rules.
- **Valuation:** They are very difficult to price using standard models.

**Key Questions:**

This leaves two big questions for any bank holding these positions:

1. How can we value (mark-to-market) these illiquid assets
   consistently with the prices of liquid, traded options?
2. How do we measure and hedge the risk of these complex positions?

---

### 1.2 The Implied Volatility Surface Approach

**Core Idea:**

Instead of modeling the underlying asset (like S&P 500) and *then*
trying to derive option prices, we model the **entire implied
volatility surface** directly.

The surface is just the collection of all IVs for all available
strikes ($K$) and maturities ($\tau$).

**Why This Matters:**

This approach is powerful because it lets us:

- Create a consistent framework for pricing illiquid derivatives.
- Measure the risk of an entire, complex portfolio of options.
- Extract the market's implied (risk-neutral) probability
  distributions.
- Calculate "Greeks" (hedge ratios) that are consistent with the
  market's "smile" and "smirk."

---

## 2. Data and Preliminary Concepts

Before we build our model, we need to define our data and key concepts:
implied volatility (IV) and moneyness.

### 2.1 Dataset Description

**Source:** OptionMetrics database

**Characteristics:**

- European Call and Put options on the S&P 500 index
- Time period: January 4, 1996 to December 31, 2019
- Total sample: 3,468,515 option quotes spanning 6,040 days

**Data Filters (following Bakshi et al., 1997):**

We exclude options that are:

- Too close to maturity (fewer than 6 days)
- Too cheap (price < $3/8) or have zero bids
- **In-the-money.** We only use out-of-the-money (OTM) options
  (calls with $M < 0$, puts with $M \geq 0$) to focus on the
  most liquid contracts.

---

### 2.2 Implied Volatility Definition

**The Black-Scholes Call Price Formula:**

This is the standard formula, which we use as a *tool*, not a *belief*.

$$C_{K,\tau} = e^{-r\tau}F_{t,\tau}\left[\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} + \frac{\sigma^2}{2}\tau}{\sigma\sqrt{\tau}}\right) - \frac{K}{F_{t,\tau}}\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} - \frac{\sigma^2}{2}\tau}{\sigma\sqrt{\tau}}\right)\right]$$

where:

- $\Phi$ is the standard normal cumulative distribution function (CDF)
- $F_{t,\tau}$ is the forward price
- $K$ is the strike price
- $\tau$ is time-to-maturity
- $\sigma$ is volatility
- $r$ is the risk-free rate

**Implied Volatility $IV_{K,\tau}$:**

The implied volatility is the value $\sigma = IV_{K,\tau}$ that,
when plugged into the Black-Scholes formula, makes the formula's
price match the *observed market price* $C^{obs}_{K,\tau}$.

It's the volatility the *market* is implying for that specific option.

**Why we use IV (and not just prices):**

- **One-to-one mapping:** There is a smooth, one-to-one
  relationship between IV and an option's price.
- **Economic meaning:** It represents the market's expectation of
  future volatility.
- **Comparable numbers:** Option prices are all over the place
  (e.g., $0.10 to $50). IVs are all in a similar, comparable range
  (e.g., 10% to 40%).
- **Industry standard:** Traders quote and negotiate in IV, not price.

**Important Note:** Using IV is **NOT** an admission that the
Black-Scholes model is correct. If the model were correct, IV would
be a single, flat number for all strikes and maturities. The fact
that it's *not* (the "smile" and "smirk") is exactly why we need
to model the whole surface.

---

### 2.3 Moneyness Definition

**Problem with Strike Price:**

The strike price $K$ isn't a good way to compare options across
different maturities. A $K=100$ strike is very different for a
1-month option vs. a 1-year option.

**Alternative Moneyness Measure:**

We use a scaled log-moneyness measure, $M$:

$$M = \frac{1}{\sqrt{\tau}}\log\left(\frac{F_{t,\tau}}{K}\right)$$

where the $\frac{1}{\sqrt{\tau}}$ scaling factor helps normalize
moneyness, making it more comparable across different maturities $\tau$.

**How to read $M$:**

- **OTM calls:** $M < 0$ (forward price is *below* the strike)
- **ATM options:** $M \approx 0$ (forward price is *at* the strike)
- **OTM puts:** $M \geq 0$ (forward price is *above* the strike)

---

## 3. The Static Model

This is the core of our static model. We'll specify a 5-factor
formula that can accurately describe the entire IV surface at
any single point in time.

### 3.1 Model Specification

**The Implied Volatility Surface Model:**

We model the IV $\sigma$ as a function of moneyness $M$ and
maturity $\tau$.

$$\begin{align}
\sigma(M, \tau) &= \underbrace{\beta_1}_{\text{Long-term ATM IV}} + \underbrace{\beta_2 \exp\left(-\sqrt{\tau/T_{conv}}\right)}_{\text{Time-to-maturity slope}} \\
&\quad + \underbrace{\beta_3\left(M\mathbb{1}_{\{M\geq0\}} + \frac{e^{2M} - 1}{e^{2M} + 1}\mathbb{1}_{\{M<0\}}\right)}_{\text{Moneyness slope}} \\
&\quad + \underbrace{\beta_4\left(1 - \exp(-M^2)\right)\log(\tau/T_{max})}_{\text{Smile attenuation}} \\
&\quad + \underbrace{\beta_5\left(1 - \exp(3M)\right)^3\log(\tau/T_{max})\mathbb{1}_{\{M<0\}}}_{\text{Smirk}}
\end{align}$$

**Parameters:**

- $T_{max} = 5$ years: maximum maturity in the model
- $T_{conv} = 0.25$ years (3 months): location of fast change
  in the term structure.

**Key Feature:**

The model is **linear** in its parameters $\beta_1, \ldots, \beta_5$.
This means we can estimate it easily and quickly using
(a modified) OLS regression.

---

### 3.2 The Five Factors

#### Factor 1: Long-term ATM Level ($\beta_1$)

- This is the intercept, or the baseline volatility level.
- It dominates the overall level of the entire IV surface.

#### Factor 2: Time-to-Maturity Slope ($\beta_2$)

- This captures the "term structure" of volatility (the slope
  along the maturity $\tau$ axis).
- If $\beta_2$ is positive, short-term IV is higher than
  long-term IV (backwardation).
- If $\beta_2$ is negative, the curve is upward sloping (contango).

#### Factor 3: Moneyness Slope ($\beta_3$)

- This captures the main slope across strike prices (the "smirk").
- It uses different functions for puts ($M \geq 0$) and
  calls ($M < 0$) to capture the asymmetric shape.
- A positive $\beta_3$ (typical for equities) means OTM put IVs
  are higher than OTM call IVs.

#### Factor 4: Smile Attenuation ($\beta_4$)

- This captures how the "smile" (the curvature in $M$)
  changes with maturity.
- This factor is symmetric around $M=0$ and its effect
  grows with maturity $\tau$.

#### Factor 5: Smirk ($\beta_5$)

- This captures the *asymmetry* of the smile, specifically
  for OTM calls ($M < 0$).
- This factor is needed to capture the pronounced downward
  slope for deep OTM puts (which corresponds to $M>0$,
  but is captured by $\beta_3$) and the shape for OTM calls.
  It's a key part of the "smirk."

**Economic Interpretation:**

These five factors are designed to capture the well-known
empirical facts of equity option markets:

1. **Volatility term structure:** Short-term vs. long-term vol.
2. **Volatility smile:** IV is U-shaped in strike.
3. **Volatility skew/smirk:** The U-shape is asymmetric;
   OTM puts (fear of crash) have higher IVs.
4. **Term structure of skew:** The smirk's shape changes
   with maturity.

---

### 3.3 Estimation Methodology

**Challenge:**

The model is linear, but different combinations of $\beta$s
can produce very similar surfaces. If we use simple OLS,
the estimated $\beta$ parameters can jump around erratically
from day to day, which makes no economic sense.

**Solution: Bayesian-Regularized OLS (OLS++)**

We use a Generalized Least Squares (GLS) system that is
"regularized" by adding *priors* (our beliefs) about what
the parameters should be.

**Augmented System with Priors:**

$$\begin{bmatrix} Y \\ \beta^{prior} \end{bmatrix} = \begin{bmatrix} X \\ R \end{bmatrix}\beta + \begin{bmatrix} \epsilon \\ \delta \end{bmatrix}$$

- $Y$: The vector of all observed IVs on a given day.
- $X$: The matrix of the five factor values for each option.
- $\beta^{prior}$: Our prior expectation for the $\beta$ parameters.
- $R$: A matrix that links the parameters to their priors.

**Prior Construction:**

We build smart priors using today's market data and
yesterday's estimates:

| Parameter                | Prior Mean                  | Construction                     |
|:-------------------------|:----------------------------|:---------------------------------|
| $\beta_1$ (Level)        | $ATM_{1y,t}$                | Today's observed 1-year ATM IV   |
| $\beta_2$ (Term slope)   | $f(ATM_{1y,t}, ATM_{1m,t})$ | From today's 1-mo & 1-yr ATM IVs |
| $\beta_3$ (Money slope)  | $\beta_{3,t-1}$             | Yesterday's estimated $\beta_3$  |
| $\beta_4$ (Smile atten.) | None                        | No prior                         |
| $\beta_5$ (Smirk)        | $\beta_{5,t-1}$             | Yesterday's estimated $\beta_5$  |

**Benefits of This Approach:**

- **Stability:** Provides smooth, stable parameter estimates
  over time.
- **Market-based:** Incorporates *today's* liquid ATM IV
  information directly into the estimation.
- **Prevents overfitting:** The priors "anchor" the
  regression and prevent it from finding weird,
  unrealistic $\beta$ combinations.

**Daily Estimation Process:**

For each trading day $t$:

1. Observe all option prices and compute their IVs ($Y$).
2. Calculate $M$ and $\tau$ for each option and build the
   factor matrix $X$.
3. Set up the $\beta^{prior}$ vector using today's ATM IVs
   and yesterday's $\hat{\beta}_{t-1}$.
4. Solve the augmented GLS problem to get $\hat{\beta}_t$.

---

### 3.4 Model Performance

**Root Mean Squared Error (RMSE) Comparison:**

We compare our model's pricing error (in IV points)
against other common models.

**Results by Moneyness:**

| Model         | $M \leq -0.1$ (call) | $-0.1 < M \leq 0.1$ | $M \geq 0.1$ (put) |
|:--------------|:---------------------|:--------------------|:-------------------|
| **Model (5)** | **0.0126**           | **0.0083**          | **0.0099**         |
| CT            | 0.0114               | 0.0151              | 0.0366             |
| GG            | 0.0203               | 0.0141              | 0.0482             |
| Heston        | 0.0140               | 0.0106              | 0.0217             |

**Results by Time-to-Maturity:**

| Model         | $\tau \leq 60$ | $60 < \tau \leq 180$ | $\tau \geq 180$ |
|:--------------|:---------------|:---------------------|:----------------|
| **Model (5)** | **0.0104**     | **0.0081**           | **0.0112**      |
| CT            | 0.0347         | 0.0301               | 0.0246          |
| GG            | 0.0505         | 0.0241               | 0.0385          |
| Heston        | 0.0303         | 0.0133               | 0.0111          |

**What this means:**

- Our 5-factor model performs best overall, with the
  lowest average error.
- It is especially good at pricing ATM and OTM put options,
  which traditional models like Heston struggle with.
- It is also very accurate for short-term options ($\tau \leq 60$ days).

---

### 3.5 Arbitrage-Free Property

**This is critical:** A pricing model is useless if it
creates "free money" (arbitrage) opportunities.
The two main types are:

- **Butterfly spread arbitrage:** (vertical)
- **Calendar spread arbitrage:** (horizontal)

**Testing Methodology:**

We check the model's fitted prices for these arbitrage
violations across the entire dataset.

**Results Summary (Number of Violations):**

| Maturity & Moneyness             | Observed Prices | Fitted Surface |
|:---------------------------------|:----------------|:---------------|
| $\tau \leq 60$, $M \leq 0$       | 603 (0.260%)    | 36 (0.002%)    |
| $\tau \leq 60$, $0 < M \leq 0.3$ | 714 (0.307%)    | 0 (0%)         |
| $\tau \leq 60$, $M > 0.3$        | 134 (0.038%)    | 0 (0%)         |
| $60 < \tau \leq 180$, all $M$    | 3,866 (0.314%)  | 2 (0%)         |
| $\tau > 180$, all $M$            | 14,404 (0.935%) | 0 (0%)         |

**Conclusion:**

The raw market data contains thousands of small arbitrage
violations. Our fitted surface is smooth and **eliminates
these arbitrage opportunities** almost entirely.
This is essential for any practical risk management system.

---

## 4. Applications of the Static Model

Now that we have a stable, arbitrage-free model of the surface,
what can we *do* with it? We can price derivatives, extract
probabilities, and calculate hedge ratios.

### 4.1 Derivatives Pricing

**Basic Principle:**

To get the price of any standard option, we first
calculate its $\sigma(M, \tau)$ using our fitted $\hat{\beta}$
parameters, and then plug that $\sigma$ into the
Black-Scholes formula.

**Call Option Price:**

$$c(M, \tau) = e^{-r\tau}F_{0,\tau}\left[\Phi(\delta_1(M)) - e^{-\sqrt{\tau}M}\Phi(\delta_2(M))\right]$$

**Put Option Price:**

$$p(M, \tau) = e^{-r\tau}F_{0,\tau}\left[-\Phi(-\delta_1(M)) + e^{-\sqrt{\tau}M}\Phi(-\delta_2(M))\right]$$

where:

$$\delta_1(M) = \frac{M}{\sigma(M,\tau)} + \frac{1}{2}\sigma(M,\tau)\sqrt{\tau}$$

$$\delta_2(M) = \frac{M}{\sigma(M,\tau)} - \frac{1}{2}\sigma(M,\tau)\sqrt{\tau}$$

**Application:**

This allows us to price:

- Illiquid options with non-standard strikes or maturities.
- OTC derivatives with complex payoffs.
- Exotic options (if they can be decomposed into vanilla options).

---

### 4.2 Risk-Neutral Density Extraction

**Breeden-Litzenberger Formula:**

This famous formula shows that the second derivative of
option prices (with respect to strike $K$) gives you
the market's implied probability distribution.

$$g_\tau(K) = e^{r\tau}\frac{\partial^2 C(K,\tau)}{\partial K^2}, \quad K > 0$$

where $g_\tau(K)$ is the risk-neutral density (RND) of the
asset price at maturity $\tau$.

**Within Our Model:**

Because our $\sigma(M, \tau)$ function is smooth and
differentiable, we can analytically take the second
derivative of our pricing formula $c(M, \tau)$ to find
a smooth, arbitrage-free RND.

**Advantages:**

- Our model completes the distribution "tails" (for
  very high/low strikes) where no options are traded.
- It provides a smooth density, unlike the noisy one
  from raw market prices.
- We can compute risk-neutral moments and probabilities.

**Applications:**

- Pricing path-dependent options.
- Calculating the risk-neutral probability of a market
  crash.
- Computing risk-neutral Expected Shortfall (ES).

---

### 4.3 Option Greeks for Hedging

**Motivation:**

Our smooth surface allows us to compute accurate,
"smile-consistent" sensitivities (Greeks) for hedging.

**Key Greeks:**

**Delta (sensitivity to underlying price):**

$$\Delta = \frac{\partial c}{\partial S} = e^{-q\tau}\left[\Phi(\delta_1) + \varphi(\delta_1)\frac{\partial\sigma}{\partial M}\right]$$

**Gamma (convexity in underlying price):**

$$\Gamma = \frac{\partial^2 c}{\partial S^2} = \frac{e^{-q\tau}}{\sqrt{\tau}S_0}\varphi(\delta_1)\left(\frac{\partial\delta_1}{\partial M} - \delta_1\frac{\partial\delta_1}{\partial M}\frac{\partial\sigma}{\partial M} + \frac{\partial^2\sigma}{\partial M^2}\right)$$

**Vega (sensitivity to volatility):**

$$\vartheta = \frac{\partial c}{\partial V} = \frac{\partial c}{\partial\sigma} = e^{-r\tau}F_{0,\tau}\varphi(\delta_1)\sqrt{\tau}$$

**Key Features:**

- These are **model-free** Greeks; they don't assume
  Black-Scholes is correct. They respect the smile.
- This is crucial for hedging illiquid OTC options.
- They are more accurate than traditional Greeks that
  assume a flat IV.

**Practical Use:**

- **$\Delta$-hedging:** Neutralize first-order price risk.
- **$\Gamma$-hedging:** Use other options to neutralize
  convexity risk.
- **Vega-hedging:** Use other options to neutralize
  volatility risk.

---

## 5. The Dynamic Model

The static model is just a snapshot. But the surface *moves*.
The dynamic model (JIVR) describes how the *entire* surface
and the underlying asset *evolve together* over time.

### 5.1 Motivation and Framework

**The JIVR Model:**

JIVR = **J**oint dynamics of returns and **I**mplied
**V**olatility surface

**Core Idea:**

Instead of the standard approach (model returns $\to$
derive option prices), we:

1. Model the stock returns AND the five IV surface
   factors ($\beta_1, \dots, \beta_5$) *jointly*.
2. Use forward-looking information from the option
   market to help predict the dynamics.
3. This allows us to forecast the *entire distribution*
   of a portfolio.

**Key Innovation:**

We force the variance of the S&P 500 return process
to be "anchored" to the 1-month ATM implied
volatility from our surface. This creates a direct,
forward-looking link between the options market and
the stock market.

---

### 5.2 Log-Returns Dynamics

**The Return Process:**

$$Y_{t+1} = \underbrace{r_t - q_t + \lambda h_{t+1,Y}\Delta}_{\text{Equity risk premium}} - \underbrace{\psi(\sqrt{h_{t+1,Y}\Delta})}_{\text{Convexity correction}} + \sqrt{h_{t+1,Y}\Delta}\epsilon_{t+1,Y}$$

where:

- $Y_{t+1} = \log(S_{t+1}/S_t)$ is the log-return
- $\Delta = 1/252$ (daily)
- $\epsilon_{t,Y}$ is a standardized NIG (Normal
  Inverse Gaussian) shock.

**Annualized Variance Process (NGARCH-type):**

$$h_{t+1,Y} = V_t + \kappa_Y(h_{t,Y} - V_t) + a_Y h_{t,Y}\left(\epsilon^2_{t,Y} - 1 - 2\gamma_Y\epsilon_{t,Y}\right)$$

where:

- $\kappa_Y$ is the speed of mean reversion.
- $a_Y$ is the variance-of-variance.
- $\gamma_Y$ captures the "leverage effect" (volatility
  spikes when returns are negative).

**Forward-Looking Volatility Anchor:**

This is the key link. The variance $h_{t,Y}$
mean-reverts to $V_t$, which is defined as:

$$\sqrt{V_t} = \omega_Y \sigma\left(M=0, \tau=\frac{1}{12}, \beta_t\right)$$

$V_t$ is just the 1-month ATM implied volatility from
*today's* IV surface.

**Key Feature:**
The stock's variance $h_{t,Y}$ is always being pulled
towards the 1-month IV. This connects realized and
implied volatility.

---

### 5.3 Long-Term ATM Level Dynamics

**Factor $\beta_1$ (Long-term level):**

This factor (the main level of the IV surface) is
modeled as a VAR(5) process, with its own
NGARCH-type variance.

$$\beta_{t+1,1} = \alpha_1 + \sum_{j=1}^5 \theta_{1,j}\beta_{t,j} + \sqrt{h_{t+1,1}\Delta}\epsilon_{t+1,1}$$

**Variance Process:**

$$h_{t+1,1} = U_t + \kappa_1(h_{t,1} - U_t) + a_1 h_{t,1}\left(\epsilon^2_{t,1} - 1 - 2\gamma_1\epsilon_{t,1}\right)$$

**Volatility-of-Volatility Anchor:**

Just like the stock return, the variance of $\beta_1$ is
*also* anchored to the 1-month ATM IV.

$$\sqrt{U_t} = \omega_1 \sigma\left(0, \frac{1}{12}, \beta_t\right)$$

**Interpretation:**
The volatility-of-volatility is proportional to the
level of volatility itself, a well-known stylized fact.

---

### 5.4 Other Surface Factor Dynamics

**For factors $i = 2, 3, 4, 5$:**

These factors also follow a VAR(5) process with
their own NGARCH variance:

$$\beta_{t+1,i} = \alpha_i + \sum_{j=1}^5 \theta_{i,j}\beta_{t,j} + \nu\beta_{t-1,2}\mathbb{1}_{\{i=2\}} + \sqrt{h_{t+1,i}\Delta}\epsilon_{t+1,i}$$

**Variance Process:**

$$h_{t+1,i} = \sigma^2_i + \kappa_i(h_{t,i} - \sigma^2_i) + a_i h_{t,i}\left(\epsilon^2_{t,i} - 1 - 2\gamma_i\epsilon_{t,i}\right)$$

**Key Features:**

- The VAR structure captures how the factors move
  together (e.g., how the smirk changes when the
  term structure moves).
- These variance processes mean-revert to a
  *constant* level $\sigma^2_i$, not the
  forward-looking IV.

---

### 5.5 Innovation Structure

**Distribution:**

All 6 shocks ($\epsilon_{t,Y}, \epsilon_{t,1}, \ldots, \epsilon_{t,5}$)
follow standardized **NIG distributions** to capture
fat tails and skewness.

**Dependence Structure:**

The 6 shocks are linked together using a **Gaussian copula**.
This allows us to model their correlation.

**Estimated Correlation Matrix:**

|             | (1) Returns | (2) Level | (3) Term | (4) Money | (5) Smile | (6) Smirk |
|:------------|:------------|:----------|:---------|:----------|:----------|:----------|
| (1) Returns | 1.00        |           |          |           |           |           |
| (2) Level   | -0.55       | 1.00      |          |           |           |           |
| (3) Term    | -0.69       | 0.14      | 1.00     |           |           |           |
| (4) Money   | 0.03        | -0.03     | -0.01    | 1.00      |           |           |
| (5) Smile   | -0.22       | 0.25      | 0.12     | 0.28      | 1.00      |           |
| (6) Smirk   | -0.34       | 0.17      | 0.37     | 0.13      | -0.05     | 1.00      |

**Key Observations:**

- **Returns vs. Level (-0.55):** Strong leverage effect.
  Market drops, volatility (level) spikes.
- **Returns vs. Term slope (-0.69):** Market drops,
  the term structure slope $\beta_2$ spikes (meaning
  short-term vol spikes *more* than long-term vol,
  i.e., backwardation).
- **Term slope vs. Smirk (0.37):** These two factors
  move together, as both tend to increase during
  market stress.

---

### 5.6 Estimation

**Procedure:**

We use a two-step process:

1. **Marginal estimation:** Estimate each of the 6
   univariate processes (return, $\beta_1, \dots, \beta_5$)
   separately using maximum likelihood.
2. **Copula estimation:** Get the standardized residuals
   from step 1 and estimate the correlation matrix.

**Goodness-of-Fit:**

Cramér-von Mises test p-values (high is good):

| Process                  | p-value |
|:-------------------------|:--------|
| S&P 500 returns          | 29.4%   |
| Level ($\beta_1$)        | 65.3%   |
| Term slope ($\beta_2$)   | 85.2%   |
| Money slope ($\beta_3$)  | 58.1%   |
| Smile atten. ($\beta_4$) | 65.6%   |
| Smirk ($\beta_5$)        | 30.8%   |

All p-values are high, indicating the NIG-NGARCH
model is a good fit for all 6 processes.

**Comparison with Nested Models:**

Out-of-sample log-likelihood (higher is better):

| Model Component       | Total joint LL |
|:----------------------|:---------------|
| BS AR(1)              | 75,785         |
| Gaussian GARCH        | 81,452         |
| Gaussian NGARCH       | 81,713         |
| NIG NGARCH            | 82,748         |
| **JIVR (Full Model)** | **85,873**     |

**Conclusion:** The full JIVR model, with all its
components (NIG, NGARCH, copula, and anchors), is
significantly better at explaining the joint dynamics
than simpler alternatives.

---

## 6. Applications of the Dynamic Model

A dynamic model is built for forecasting. We can now
simulate future market scenarios to measure the risk
of complex option portfolios.

### 6.1 Forecasting Option Portfolio Returns

**Methodology:**

1. **Estimate:** For each year $N$ (from 2007-2020),
   we estimate the model using all data up to $N-1$.
2. **Simulate:** For each day $t$ in year $N$, we run
   thousands of simulations of the JIVR model
   forward for $d$ days (e.g., $d=1$ or $d=5$).
   This gives us simulated future stock prices
   $S_{t+d}$ and future $\beta_{t+d}$ vectors.
3. **Price:** For each simulation path, we re-price
   our option portfolio using the new $S_{t+d}$ and
   the new IV surface $\sigma(M, \tau, \beta_{t+d})$.
4. **Distribution:** This gives us a full profit/loss
   distribution for our portfolio over the next $d$ days.
5. **Risk:** We can now calculate VaR, CVaR, etc.,
   from this simulated distribution.

**Portfolio Types Tested:**

- **Straddles:** Long call + long put (at-the-money).
  Benefits from a large volatility increase.
- **Strangles:** Long OTM call + long OTM put.
  Benefits from a very large price move in
  either direction.

---

### 6.2 VaR Coverage Tests

**Value-at-Risk (VaR):**

The loss level that we are $\alpha$% confident
will not be exceeded.

$$\text{VaR}_{\alpha} = -\inf\{x : P(\text{Return} \leq x) \geq \alpha\}$$

**Coverage Test:**

We check if our 1% VaR model was *actually* breached
about 1% of the time in our out-of-sample test.

**Results for Straddles (1-day and 5-day horizons):**

| Quantile | TmT  | Breaches (1-day) | p-value | Breaches (5-day) | p-value |
|:---------|:-----|:-----------------|:--------|:-----------------|:--------|
| 1%       | 1 mo | 1.11%            | 53.25%  | 0.71%            | 6.72%   |
| 1%       | 3 mo | 0.79%            | 20.30%  | 0.74%            | 10.05%  |
| 1%       | 6 mo | 0.77%            | 14.52%  | 1.02%            | 89.93%  |
| 5%       | 1 mo | 3.43%            | 0%      | 2.72%            | 0%      |
| 5%       | 3 mo | 2.95%            | 0%      | 4.11%            | 1.28%   |
| 5%       | 6 mo | 3.04%            | 0%      | 4.34%            | 6.63%   |

**Interpretation:**

- **1% VaR:** The model works very well. The
  observed breaches (e.g., 1.11%, 0.79%) are
  statistically indistinguishable from the
  target 1.0%.
- **5% VaR:** The model is a bit too conservative
  (e.g., it predicted a 5% breach rate, but only
  3.43% happened). It over-estimated the risk.

**Key Insight:**

The JIVR model provides reliable and slightly
conservative risk measures for complex option portfolios,
especially for extreme tail events (1% VaR).

---

### 6.3 VIX Distribution Forecasting

We can also use our model to forecast the VIX index.

**The VIX Index:**

The VIX is calculated from a strip of OTM
puts and calls, approximating the Carr-Madan
formula for a log-payoff.

$$\text{VIX}^2 \approx \frac{2}{\tau}\left[\sum \text{OTM Puts} + \sum \text{OTM Calls}\right]$$
(weighted by $1/K^2$)

**JIVR Forecasting Approach:**

1. Start with today's surface $\beta_t$.
2. Simulate the JIVR model forward one day to get
   thousands of possible $\beta_{t+1}$ vectors.
3. For *each* simulated $\beta_{t+1}$, we price
   the entire strip of OTM options needed for the
   VIX calculation.
4. We then apply the VIX formula to each of these
   simulated option strips.
5. This gives us a full forecast *distribution*
   for the VIX index tomorrow.

**Comparison:**

We compare this to a simpler "Direct Model" that
just models the VIX index by itself (as a
univariate AR-NGARCH process).

**Out-of-Sample Performance (Log-likelihood, higher is better):**

| Year      | JIVR          | Direct Model  | p-value |
|:----------|:--------------|:--------------|:--------|
| 2014      | -345.82       | -352.33       | 15.3%   |
| 2015      | -438.68       | -430.55       | 89.9%   |
| 2016      | -372.52       | -379.62       | 9.5%    |
| 2017      | -251.49       | -269.93       | 0.1%    |
| 2018      | -426.38       | -445.06       | 0.1%    |
| 2019      | -360.65       | -362.01       | 38.7%   |
| 2020      | -518.95       | -537.27       | 0.3%    |
| **Total** | **-2,714.49** | **-2,776.77** | **0%**  |

**Conclusion:**

The **JIVR approach significantly outperforms** the
direct model. The 0% p-value for the total sample
is a decisive rejection of the simpler model.

**Why JIVR Performs Better:**

- The JIVR model uses information from the *entire*
  IV surface, not just the VIX value.
- It correctly captures the complex, joint
  dynamics between the surface, the underlying
  stock, and their volatilities.
- It provides a single, consistent framework for
  pricing *all* options, including the VIX.

---

## 7. Comprehensive Summary

Let's summarize the key takeaways from both the
static and dynamic models.

### 7.1 Static Model: Key Takeaways

- **Model:** A 5-factor parametric model for the
  IV surface that is smooth, arbitrage-free,
  and has an economic interpretation.
- **Estimation:** A stable "OLS++" (Bayesian-regularized)
  method that anchors the fit to liquid market data.
- **Applications:** Mark-to-market illiquid options,
  extract smooth risk-neutral densities (RNDs),
  and compute smile-consistent Greeks for hedging.

---

### 7.2 Dynamic Model: Key Takeaways

- **Framework:** The JIVR (Joint Implied Volatility
  and Returns) model.
- **Dynamics:** A joint VAR-NGARCH process with
  NIG shocks and a copula to link them all.
- **Key Feature:** It's a *forward-looking* model.
  The stock's variance is "anchored" to the
  1-month ATM IV from the options market.
- **Applications:** Forecasting the P&L distribution
  of complex option portfolios, calculating
  reliable VaR/CVaR, and forecasting the
  VIX distribution.

---

### 7.3 Comparison with Standard Approach

| Aspect               | Standard Approach        | IV Surface Approach (JIVR)   |
|:---------------------|:-------------------------|:-----------------------------|
| **Starting point**   | Model stock returns      | Model IV surface             |
| **Option prices**    | An *output* of the model | An *input* to the model      |
| **Information**      | Historical returns only  | Returns + option prices      |
| **Forward-looking**  | No                       | **Yes** (via IV anchors)     |
| **Calibration**      | Often complex, unstable  | Direct, stable (daily fit)   |
| **Greeks**           | Model-dependent          | Model-free, smile-consistent |
| **Illiquid options** | Hard to price            | Easy to price                |

---

### 7.4 Practical Implications

**For Risk Managers:**

- Get better, more reliable VaR/CVaR estimates for
  option portfolios.
- Ability to stress-test the *entire* IV surface,
  not just the stock price.
- Consistent mark-to-market for illiquid OTC books.

**For Traders:**

- Use smile-consistent Greeks for more accurate
  hedging.
- Identify relative value opportunities across the
  IV surface.

**For Structurers:**

- Price exotic options in a way that is
  consistent with the vanilla market.
- Better assess the model risk of new products.

---

## 8. Technical Appendices

This section provides the detailed mathematical formulas
(like Carr-Madan) and definitions (like the NIG
distribution) that sit behind our models.

### 8.1 The Carr-Madan Formula (Detailed)

**General Statement:**

For a twice-differentiable payoff function $f$, strike
level $k$, and maturity $\tau$:

$$\mathbb{E}^{\mathbb{Q}}[e^{-r\tau}f(S_\tau)] = f(k)e^{-r\tau} + f'(k)[C(k,\tau) - P(k,\tau)] + \int_0^k f''(K)P(K,\tau)\,dK + \int_k^{\infty} f''(K)C(K,\tau)\,dK$$

**Interpretation:**

- Any European derivative can be *statically* hedged
  (no rebalancing) using a cash position,
  a forward, and a continuum of OTM puts and calls.
- This provides a model-free valuation formula.

---

### 8.2 Risk-Neutral Density from IV Surface

**Starting from Breeden-Litzenberger:**

$$g_\tau(K) = e^{r\tau}\frac{\partial^2 C(K,\tau)}{\partial K^2}$$

**Within Model (5):**

The density is found by applying the chain rule to the
model's price function $c(M, \tau)$, using the
relationship between strike $K$ and moneyness $M$:

$$M = \frac{1}{\sqrt{\tau}}\log\frac{F_{0,\tau}}{K} \implies \frac{\partial M}{\partial K} = -\frac{1}{K\sqrt{\tau}}$$

Applying the chain rule twice to $\frac{\partial^2 C}{\partial K^2}$
gives the final RND formula.

---

### 8.3 NIG Distribution Properties

**Normal Inverse Gaussian (NIG) Distribution:**

A flexible distribution that can capture skewness
and fat tails (kurtosis).

**Properties:**

- **Flexible:** Controlled by 4 parameters.
- **Parameters:**
    - $\mu$: location (mean)
    - $\delta$: scale (variance)
    - $\alpha$: tail heaviness
    - $\beta$: asymmetry (skewness)

**Standardized NIG:**

In our GARCH models, we use a *standardized*
version, where the parameters are set so that
the distribution always has a **mean = 0** and
a **variance = 1**. This makes the shocks
comparable to a standard N(0,1) shock, but
with user-defined skew and fat-tails.

