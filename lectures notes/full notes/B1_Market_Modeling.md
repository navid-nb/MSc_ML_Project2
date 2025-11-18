# Market Modeling (Futures & Options): Complete Reference Guide

## Futures & Options

### Futures

A futures (or forward) contract obliges both parties to trade the
asset at a predetermined price $F$ on a future date $T$. This
obligation holds regardless of the initial spot price $S_0$
(the price when the contract was initiated) or the future
spot price $S_T$ (the market price when the contract expires).

Long futures payoff: $\Pi_{\text{future}} = S_T - F$

Short futures payoff: $\Pi_{\text{future}} = F - S_T$

Risk-neutral pricing (constant $r$):
$$F_t = S_t\, e^{r(T-t)}$$

### Options (European)

An option gives the holder the right, but not the obligation, to
buy (a call) or sell (a put) an asset for a predetermined strike
price $K$ on a specific expiration date $T$. The payoff at expiration
($T$) depends on the asset's spot price $S_T$.

European call payoff: $(S_T - K)_+$

European put payoff: $(K - S_T)_+$

An option is **in-the-money** if exercising it immediately would yield
a positive intrinsic value ($S_T > K$ for a call; $K > S_T$ for a put).
Conversely, an option is **out-of-the-money** if exercising it
immediately would yield a zero intrinsic value.

European option price under $\mathbb{Q}$:
$$C_t^{\text{Euro}} = e^{-r(T-t)}\,\mathbb{E}^Q[(S_T - K)_+]$$

### European vs American Options

#### European

- Can only be exercised at $T$.
- Valuation uses the discounted expectation at maturity.

#### American

- Can be exercised at any $\tau \in [t,T]$.
- Price is an optimal stopping problem:

$$
C_t^{\text{Amer}} = \sup_{\tau \in [t,T]}
\mathbb{E}^Q\!\left[e^{-r(\tau - t)} (S_\tau - K)_+ \right]
$$

#### Properties:

- American call on **non-dividend** assets: $C^{\text{Amer}} = C^{\text{Euro}}$
- American call on **dividend** assets: $C^{\text{Amer}} \ge C^{\text{Euro}}$
- American put is more valuable than European put (both dividend and
  non-dividend assets): $P^{\text{Amer}} \ge P^{\text{Euro}}$

The American call on a non-dividend asset equals the European call
because early exercise is never optimal: it costs the holder the
remaining time value and foregoes interest on the strike price.

However, on a **dividend-paying asset**, the American call is more
valuable ($C^{\text{Amer}} \ge C^{\text{Euro}}$) because it may be
optimal to exercise just before a large dividend is paid.
By exercising early, the holder receives the stock and is therefore
eligible to collect the dividend, an economic benefit that can
outweigh the time value lost.

The American put is more valuable because early exercise can be optimal
regardless of dividends; by exercising a deep in-the-money put, the
holder receives the strike price cash ($K$) sooner, which can be
invested to earn interest, potentially outweighing the lost time value.

## $\mathbb{P}$ vs $\mathbb{Q}$ in Asset Pricing

In asset pricing, there exist two different measures:

* **$\mathbb{P}$** = real-world (historical) measure (used for statistics)
* **$\mathbb{Q}$** = risk-neutral measure (used for pricing)

Writing $\mathbb{E}^P$ makes it explicit that the moments are taken
under the **real-world distribution**, not the risk-neutral one.

Use cases:

* **$\mathbb{E}^P$** for estimating moments, vol forecasts, drift
* **$\mathbb{E}^Q$** for pricing forwards, options, variance swaps, etc.

The MGF of returns under $\mathbb{P}$ and under $\mathbb{Q}$ are
**not the same**, because:

* drifts differ (risk premium exists under $\mathbb{P}$,
  not under $\mathbb{Q}$)
* jump distributions change under $\mathbb{Q}$
* volatility-of-volatility effects differ
* risk-neutral transformations shift parameters

## Summary of Asset Pricing Workflow

### 1. Modeling Returns (historical world) (use $\mathbb{P}$)

- Observed returns are modeled under the real-world measure:
  $R_{t+1} = \alpha^P_{t+1} + \sqrt{V_{t+1}}z_{t+1} + J_{t+1}$.
- Under $\mathbb{P}$ we estimate:
    - drift $\alpha^P$
    - volatility $V$
    - jump distribution
    - raw moments, MGFs, and CGFs
- All statistical estimation and forecasting is under $\mathbb{P}$.

### 2. Risk-Neutral Transformation (move to $\mathbb{Q}$)

- For pricing, discounted prices must be $\mathbb{Q}$-martingales:
  $\mathbb{E}^Q[S_{t+1} e^{-r_{t+1}} | \mathcal{F}_t] = S_t$.
- This requires changing the drift by applying risk premia
  $(\lambda_t, \gamma_t)$ via the Radon–Nikodym derivative.
- This produces the **risk-neutral MGF/CGF**, which differs from
  the $\mathbb{P}$ version.

### 3. Pricing Forwards & Options (use $\mathbb{Q}$)

- All derivative prices are expectations under $\mathbb{Q}$:
    - Forwards: $\mathbb{E}^Q[S_T e^{-\sum r_u}]$
    - Options:  $\mathbb{E}^Q[(S_T - K)_+ e^{-\sum r_u}]$
- All Fourier/characteristic-function pricing is computed
  under $\mathbb{Q}$: $C_X^Q(\xi) = \mathbb{E}^Q[e^{i\xi X}]$.
- $\Pi_1$, $\Pi_2$, and affine-model coefficients use $\mathbb{Q}$ MGFs.

### 4. Hedging & Risk Management (both $\mathbb{P}$ and $\mathbb{Q}$)

- Option values used in hedges come from $\mathbb{Q}$.
- Hedging error and risk measurements use $\mathbb{P}$ because they
  depend on the real-world distribution of future returns.

---

## 1. Moment Generating Function (MGF) (Laplace Transform)

The MGF is a function that generates the moments of a distribution
by taking derivatives at zero. It is useful because many pricing
formulas (for forwards, options, and other derivatives) require
evaluating the MGF of future returns.

MGF is a **Laplace transform** and **not Fourier** because $e^{\xi x}$ is
not bounded, so the integral can diverge for heavy-tailed distributions.
When integral diverges, MGF DNE.

The variable $\xi$ is a real-valued variable that represents the argument 
of the transform.

Limitations:

- MGFs may not exist for heavy-tailed distributions → use
  characteristic functions.
- we do not know the true MGF → approximate using a Taylor
  expansion whose coefficients depend on the raw moments of returns
  (moments are estimated and forecasted from empirical data).
- MGF only exists if it is finite in a neighborhood of zero; for
  example, the Student-t distribution has no MGF because it diverges.

### Definition

General formula:

$$M_X(\xi) = \mathbb{E}^P[e^{\xi X}]$$

MGF generates raw moments through derivatives:

$$M_X'(0) = \mathbb{E}^P[X]$$
$$M_X''(0) = \mathbb{E}^P[X^2]$$
$$\dots$$
$$M_X^{(k)}(0) = \mathbb{E}^P[X^k]$$

### Moments

Moments are expected powers of the random variable.
They give a structured way to describe the distribution's
location, spread, and shape.

$k$-th **raw moment** of $X$: $$\mu_k' = \mathbb{E}[X^k]$$

- Examples:
    - $k = 1$: $\mathbb{E}[X]$ → the mean
    - $k = 2$: $\mathbb{E}[X^2]$ → used to compute variance
    - higher $k$: describe shape, like skewness and how heavy the
      tails are

**Central moments** use $(X - \mathbb{E}[X])$ instead of $X$:

- Second central moment: $\mathbb{E}[(X - \mathbb{E}[X])^2]$ = ... = $\mathbb{E}[X^2] - \mathbb{E}[X]^2$ = variance
- Third central moment: $\mathbb{E}[(X - \mathbb{E}[X])^3]$ = used to calculate skewness

### Taylor Expansion of MGF

MGF can be approximated near a point using its derivatives.

Around $0$ (Maclaurin series), a function $f$ can be written as

$$f(\xi) \approx f(0) + f'(0)\,\xi + \frac{f''(0)}{2!}\,\xi^2 + \frac{f^{(3)}(0)}{3!}\,\xi^3 + \cdots = \sum_{k=0}^{\infty} \frac{f^{(k)}(0)}{k!} \xi^k$$

therefore,

$$M_X(\xi) = \mathbb{E}^P[e^{\xi X}]
= \mathbb{E}^P\left[\sum_{k=0}^{\infty} \frac{(\xi X)^k}{k!}\right]
= \sum_{k=0}^{\infty} \frac{\xi^k}{k!}\mathbb{E}^P[X^k]$$

(requires all moments exist)

### Integration with Distributions

If $X$ has density $f_X$:

$$M_X(\xi) = \int_{\mathbb{R}} e^{\xi x} f_X(x) \, dx$$

If $X$ is a discrete r.v.:

$$M_X(\xi) = \sum_i{e^{\xi x_i} p(x_i)}$$

### Independence Property

If $X_1, X_2, \ldots$ are independent:

$$M_{\sum_i X_i}(\xi) = \prod_i M_{X_i}(\xi)$$

### MGFs for Common Distributions

#### Normal $\mathcal{N}(\mu, \sigma^2)$

$$M_X(\xi) = e^{\mu \xi + \frac{1}{2}\sigma^2\xi^2}$$

#### Gamma $\Gamma(\alpha, \beta)$ (mean $\alpha\beta$, variance $\alpha\beta^2$)

$$M_X(\xi) = (1 - \xi\beta)^{-\alpha} \quad \text{for } \xi < \frac{1}{\beta}$$

**Critical:** Only defined for $\xi < 1/\beta$ (not all $\mathbb{R}$)

#### Poisson($\lambda$)

$$M_X(\xi) = e^{\lambda(e^\xi - 1)}$$

---

## 2. Cumulant Generating Function (CGF)

### Definition

$$\psi_X(\xi) = \log(M_X(\xi))$$

Cumulant generating functions (CGFs) produce **cumulants** through
derivatives at zero.

Cumulants are often more interpretable than
the raw moments generated by MGFs because:

- the first cumulant is the **mean**.
  $$\frac{\partial \psi_X}{\partial \xi}(0) = \frac{\partial M_X / \partial \xi(0)}{M_X(0)} = \mathbb{E}^P[X]$$
- the second is the **variance**.
  $$\frac{\partial^2 \psi_X}{\partial \xi^2}(0) = \dots = \text{Var}^P[X]$$
- the third equals the **third central moment** (used to calculate skewness).
  $$\frac{\partial^3 \psi_X}{\partial \xi^3}(0) = \dots = \mathbb{E}^P[(X - \mathbb{E}^P[X])^3]$$

---

## 3. Complex Numbers Review

### Form

$$z = a + bi \quad \text{where } i^2 = -1$$

### Key Operations

- **Real part:** $\text{Re}(z) = a$
- **Imaginary part:** $\text{Im}(z) = b$
- **Conjugate:** $\bar{z} = a - bi$
- $\text{Re}(z) = \frac{1}{2}(z + \bar{z})$
- $\text{Im}(z) = \frac{1}{2i}(z - \bar{z})$

### Polar Form

- **Modulus:** $|z| = \sqrt{a^2 + b^2}$
- $z = r(\cos \varphi + i \sin \varphi) = r e^{i\varphi}$

### Euler's Formula

$$\exp(i\varphi) = \cos \varphi + i \sin \varphi$$

---

## 4. Characteristic Function (CF) (Fourier Transform)

The CF is a Fourier Transform of the probability distribution because
it always exists and uses complex exponential with imaginary unit $i$.

### Definition

$$C_X(\xi) = \mathbb{E}[e^{i\xi X}] = M_X(i\xi)$$

### Key Advantage over MGF

CF **Always exists** when MGF doesn't (because MGF integral diverges),
therefore characteristic function can handle heavy-tailed distributions
like Student-t that MGF cannot.

### With Density

$$C_X(\xi) = \int_{-\infty}^{\infty} e^{i\xi x} f_X(x) \, dx$$

---

## CFs for Common Distributions

### Normal $\mathcal{N}(\mu, \sigma^2)$

$$C_X(\xi) = e^{\mu \xi i - \frac{1}{2}\sigma^2\xi^2}$$

### Gamma $\Gamma(\alpha, \beta)$

$$C_X(\xi) = (1 - \xi\beta i)^{-\alpha}$$

**Note:** Now defined for all $\xi \in \mathbb{R}$

---

## 5. CF to PDF & CDF using Inverse Fourier Transform

### PDF:

$$f_X(x) = \frac{1}{2\pi}\int_{-\infty}^{\infty} \exp(i\xi x) C_X(\xi) \, d\xi = \frac{1}{2\pi}\int_{-\infty}^{\infty} \exp(i\xi x) M_X(i\xi) \, d\xi$$

### Gil-Pelaez Theorem (for CDF):

If $F_X$ is continuous at $x$:

$$F_X(x) = \frac{1}{2} - \frac{1}{\pi}\int_0^{\infty} \frac{\text{Im}[e^{-i\xi x}C_X(\xi)]}{\xi} \, d\xi = \frac{1}{2} - \frac{1}{\pi}\int_0^{\infty} \frac{\text{Re}[e^{-i\xi x}C_X(\xi)]}{i\xi} \, d\xi$$

---

## 6. Discrete Time Model Structure (Options & Futures)

### Returns Model

$$R_{t+1} = \log(S_{t+1}/S_t) = \alpha^P_{t+1} + \sqrt{V_{t+1}} z_{t+1} + J_{t+1}$$

* **Model Type:**
    - A discrete-time **Stochastic Volatility with Jumps (SVJ)** model.
    - More realistic (better captures properties observed in real-world
      asset returns) than GARCH and Black-Scholes models.
* **Decomposition:** The return is split into a predictable component
  (the drift $\alpha^P_{t+1}$) and an unpredictable innovation
  ($\sqrt{V_{t+1}} z_{t+1} + J_{t+1}$). This innovation is further
  split into a "normal" diffusive move ($\sqrt{V_{t+1}} z_{t+1}$)
  and an "extreme" jump move ($J_{t+1}$).
* **Stochastic Volatility ($V_{t+1}$):** The core feature is that
  volatility is not constant. The fact that $V_{t+1}$ is
  $\mathcal{F}_t$-measurable means the variance for the *next* period
  is known based on information available *this* period. This allows
  the model to capture **volatility clustering** (periods of high
  volatility tend to be followed by periods of high volatility).
* **Jumps ($J_{t+1}$):** The jump component is included to capture
  **fat tails (kurtosis)** and **skewness**. These are sudden, large
  price movements (like market crashes or earnings surprises) that
  are not well-explained by a purely normal diffusion process.
* **Filtration ($\mathcal{F}_t$):** Is a mathematical representation
  of "all information available at time $t$." It is the set of all
  past events (shocks and jumps) that are used to predict the next
  period's drift and volatility.

### Components

- $\alpha^P_{t+1}$: drift under real-world measure $\mathbb{P}$ (predictable, $\mathcal{F}_t$-measurable)
- $V_{t+1}$: stochastic volatility (predictable, $\mathcal{F}_t$-measurable)
- $z_{t+1}$: iid $\mathcal{N}(0,1)$ noise
- $J_{t+1}$: jump process
- $\mathcal{F}_t = \sigma(\{z_u, J_u\}_{u=1}^t)$: filtration generated by risk sources

**Key assumption:** Conditionally on $\mathcal{F}_t$, the diffusion $\sqrt{V_{t+1}}z_{t+1}$ and jump $J_{t+1}$ are
independent.

### Why **SVJ**:

* Unlike the **Black-Scholes** model, which assumes constant volatility
  and log-normal (Gaussian) returns, SVG explicitly allows
  for non-constant, stochastic volatility $V_{t+1}$ and the
  "fat-tailed" distributions (kurtosis) and "skews" seen in markets,
  which it generates via the jump process $J_{t+1}$.
* Unlike standard **GARCH** models, which model changing volatility
  based on past shocks $z_t$, SVJ adds a distinct, separate
  **jump process** $J_{t+1}$ to capture large, discontinuous movements
  that are not just an extension of the normal volatility process.

### Why Model Log-Returns (vs. Prices)?

Modeling the log-returns ($R_t$) is preferred over modeling the asset price ($S_t$) directly for two primary reasons:

1. **Statistical Properties:** Asset prices ($S_t$) themselves
   are **non-stationary** (their mean and variance change over time,
   and they trend). In contrast, log-returns ($R_t$) are far closer
   to being **stationary** (mean-reverting, stable variance), which
   is a fundamental requirement for most time-series analysis and
   modeling.

2. **Mathematical Convenience (Time Aggregation):** Log-returns are
   **time-additive**. The total return over a long period ($T$) is
   simply the sum of all the single-period returns. This makes it
   mathematically straightforward to scale the model from a single
   day up to the option's expiry date.
   $$\log(S_T/S_0) = \sum_{t=1}^T R_t$$

---

## 7. Expected Price and Log-Return Drift (Options & Futures)

**Goal:** "How do we get the expected future *price* from our model of log-returns?"

* **The Problem:** Our model is for log-returns ($R_{t+1} = \log(S_{t+1}/S_t)$), which has a drift of $\alpha^P$. But
  for pricing, we care about the expected price ($\mathbb{E}[S_{t+1}]$), which is based on the simple return and has a
  drift of $\mu^P$.
* **Why a "Correction"?** Because of convexity (specifically, Jensen's Inequality), the expectation of the price is
  *not* just the price grown by the drift of the log-return.
  $$
  \mathbb{E}[S_{t+1}] \neq S_t \cdot e^{\mathbb{E}[\text{log-return}]}
  $$
* **The Answer:** The expected price is *higher* than this. We need to add a "convexity correction" term. This
  correction is the extra value we expect, and it comes from the uncertainty in the model:
    1. The normal volatility ($V_{t+1}$)
    2. The jump volatility ($J_{t+1}$)

The formula simply shows that the simple-return drift ($\mu^P$) is equal to the log-return drift ($\alpha^P$) **plus**
this positive correction term.
$$
\text{Simple Drift } (\mu^P) = \text{Log Drift } (\alpha^P) + \text{Correction Term}
$$

### Key Formulas & Relationships

The relationship between the expected price, simple returns, and log-return drift is defined by these formulas.

1. **Expected Price:** The expected future price is defined using the simple-return drift parameter $\mu^P_{t+1}$:
   $$\mathbb{E}^P_t[S_{t+1}] = S_t e^{\mu^P_{t+1}}$$

2. **Expected Simple Return:** This links $\mu^P_{t+1}$ to the expected simple return:
   $$
   \mathbb{E}^P_t\left[\frac{S_{t+1} - S_t}{S_t}\right] = e^{\mu^P_{t+1}} - 1
   $$

3. **The Convexity Correction:** This formula connects our model's log-drift ($\alpha^P$) to the simple-return
   drift ($\mu^P$). The bracketed term is the convexity correction, which accounts for both diffusion volatility and
   jump risk.
   $$\alpha^P_{t+1} = \mu^P_{t+1} - \left[\frac{1}{2}V_{t+1} + \psi_{J_{t+1}|\mathcal{F}_t}(1)\right]$$

---

## 8. Future (Forward) Contract Pricing

Long futures payoff: $\Pi_{\text{future}} = S_T - F$

Short futures payoff: $\Pi_{\text{future}} = F - S_T$

$F$: Original Futures Price, $F_t$: Current Futures Price at $t$,
${Value}_t$: The Current Contract Value

### Time-$t$ Value of a Long Contract

The time-$t$ value of a long futures contract is the discounted risk-neutral expectation of its payoff:

$$\text{Value}_t = \mathbb{E}^Q_t\left[e^{\left(-\sum_{u=t+1}^T r_u\right)}\Pi_{\text{future}}\right]$$

Substituting the long payoff $\Pi_{\text{future}} = S_T - F$:

$$\text{Value}_t = \mathbb{E}^Q_t\left[e^{\left(-\sum_{u=t+1}^T r_u\right)}(S_T - F)\right]$$

This can be rewritten by splitting the expectation:

$$\text{Value}_t = S_t \mathbb{E}^Q_t\left[e^{\left(\sum_{u=t+1}^T (R_u - r_u)\right)}\right] - P(t,T)F$$

This formula applies the fundamental asset pricing equation: the value
of a contract at time $t$ is its expected future payoff under the
risk-neutral measure ($\mathbb{Q}$), discounted back to today.

* **General Formula vs. Simple Formula:** The general formula
  $\mathbb{E}^Q_t[\dots]$ accounts for **stochastic (random)
  interest rates** ($r_u$), which is why the discount factor is
  *inside* the expectation. The simpler formula $F_t = S_t\, e^{r(T-t)}$
  assumes the interest rate $r$ is constant.

* **Short Position:** The value of a short futures contract is the
  negative of the long position:
  $\text{Value}_t^{\text{short}} = - \text{Value}_t^{\text{long}}$.

* **Right-Hand Side:** This splits the calculation into its two parts:
    1. **$- P(t,T)F$**: This is the present value of the *obligation* to
       pay the fixed price $F$. Since $F$ is a known constant, its
       expected discounted value is simply $F$ multiplied by the price
       of a zero-coupon bond that matures at $T$, which is $P(t,T)$.
    2. **$S_t \mathbb{E}^Q_t[\dots]$**: This is the present value of the
       *asset* $S_T$ that will be received. It is rewritten to show that
       today's price ($S_t$) is grown forward by the expected compounded
       *excess returns* (the asset's log-return $R_u$ minus the risk-free
       rate $r_u$).

Where:

- $P(t,T)$ = zero-coupon bond price (discount factor)
- The expectation $\mathbb{E}^Q_t[\dots]$ is the conditional **risk-
  neutral Moment-Generating Function (MGF)** of the cumulative excess
  returns, evaluated at $\xi = 1$.

**Critical observation:** This pricing approach requires the MGF of the
excess returns to exist (i.e., be finite) when evaluated at $\xi=1$.
This is a significant modeling constraint and excludes distributions
with extremely fat tails (e.g., the Student's t-distribution), which
may not have a defined MGF.

---

## 9. Defining the Risk-Neutral Measure ($\mathbb{Q}$)

Previously, to price of a future contract (${Value}_t$), we used the
risk-neutral measure ($\mathbb{E}^Q_t$). Now we need to construct
that $\mathbb{Q}$ measure from our "real-world" $\mathbb{P}$ measure.

### Radon-Nikodym Derivative (The "Conversion Key")

This formula is the "conversion key," or pricing kernel, that translates
real-world probabilities ($\mathbb{P}$) into risk-neutral "pricing"
probabilities ($\mathbb{Q}$). It does this by adding a "price of risk"
($\lambda_t$ for diffusion, $\gamma_t$ for jumps) to the model.

$$\frac{d\mathbb{Q}}{d\mathbb{P}} = e^{\left(\sum_{t=1}^T \left[-\lambda_t\sqrt{V_t}z_t - \frac{1}{2}\lambda_t^2 V_t - \gamma_t J_t - \psi_{J_t|\mathcal{F}_{t-1}}(-\gamma_t)\right]\right)}$$

Where:

- $\lambda_t$: diffusion risk premium (predictable process)
- $\gamma_t$: jump risk premium (predictable process)

---

### Martingale Condition (The Result of the Change)

For a price to be "fair" (no arbitrage), the discounted asset price must
be a **martingale** under $\mathbb{Q}$ (i.e., its expected future value
is its value today). Forcing this condition to be true reveals the exact
relationship between the real-world drift ($\alpha^P$), the risk-free
rate ($r$), and the risk premiums ($\lambda, \gamma$).

This gives the following required relationship for the log-drift:

$$\alpha^P_{t+1} = r_{t+1} + \lambda_{t+1}V_{t+1} - \frac{1}{2}V_{t+1} + \psi_{J_{t+1}|\mathcal{F}_t}(-\gamma_t) - \psi_{J_{t+1}|\mathcal{F}_t}(1-\gamma_{t+1})$$

### Risk Premium Decomposition

By combining the martingale condition with our earlier convexity
correction (Sec 7), we get this key formula. It shows that the *actual*
expected return on an asset ($\mu^P$) is the risk-free rate ($r$)
**plus** a compensation for diffusion risk **plus** a compensation for
jump risk.

$$\mu^P_{t+1} = r_{t+1} + \lambda_{t+1}V_{t+1} + \left[\psi_{J_{t+1}|\mathcal{F}_t}(-\gamma_t) - \psi_{J_{t+1}|\mathcal{F}_t}(1-\gamma_{t+1}) + \psi_{J_{t+1}|\mathcal{F}_t}(1)\right]$$

$$= r_{t+1} + \text{[diffusive risk premium]} + \text{[jump risk premium]}$$

**Interpretation:**

- $\lambda_{t+1}V_{t+1}$: compensation for diffusive (normal) risk
- Jump premium $\left[\dots\right]$: compensation for jump (crash) risk

### Risk-Neutral Noise

Changing the measure from $\mathbb{P}$ to $\mathbb{Q}$ doesn't just
change the drift; it also changes the 'shocks' themselves. The
$\mathbb{Q}$-world noise $z^Q$ and jump $J^Q$ are the original
$\mathbb{P}$-world noises, but with their means/distributions altered
by the risk premiums.

**Define Centered $\mathbb{Q}$-Noise:**
The new $\mathbb{Q}$-world noise, $z^Q_{t+1}$, is related to the $\mathbb{P}$-world noise $z_{t+1}$ by:

$$\sqrt{V_{t+1}}z^Q_{t+1} = \sqrt{V_{t+1}}z_{t+1} + \lambda_{t+1}V_{t+1}$$

where $z^Q_{t+1} \sim \mathcal{N}(0,1)$ under $\mathbb{Q}$.

**Jump under $\mathbb{Q}$:**
The jump process also changes its distribution. We simply label the new
risk-neutral jump process $J^Q_{t+1}$.

### Risk-Neutral Return Model (Final Form)

This is our original SVJ model (from Sec 6), but now written entirely in
the risk-neutral $\mathbb{Q}$-world. The $\mathbb{P}$-drift ($\alpha^P$)
has been replaced with the risk-free rate ($r$) minus a new
$\mathbb{Q}$-world convexity correction. This is the version of the model
we would use to actually price an option.

$$R_{t+1} = r_{t+1} - \left[\frac{1}{2}V_{t+1} - \psi_{J_{t+1}|\mathcal{F}_t}(-\gamma_t) + \psi_{J_{t+1}|\mathcal{F}_t}(1-\gamma_{t+1})\right] + \sqrt{V_{t+1}}z^Q_{t+1} + J^Q_{t+1}$$

The bracketed term is the **convexity correction under $\mathbb{Q}$**.

**Key insight:** Under $\mathbb{Q}$, the expected log-return (after
adjusting for convexity) is simply the risk-free rate ($r_{t+1}$).

---

## 10. Option Pricing

Section 6 defined our realistic asset model (SVJ). Section 9 showed how
to convert this into the risk-neutral ($\mathbb{Q}$) world, which is the
world we must use for "no-arbitrage" pricing.

Now, we will use this $\mathbb{Q}$-model to derive the price of a
European call option. The process is:

1. State the fundamental pricing formula (the discounted
   $\mathbb{Q}$-expectation).
2. Rewrite the formula in a way that resembles the famous
   Black-Scholes formula ($S_t \Pi_1 - K P(t,T) \Pi_2$).
3. Show how to compute the two "probability" terms ($\Pi_1, \Pi_2$)
   using our complex SVJ model.

### The Fundamental Pricing Formula

The call option payoff at maturity $T$ is $(S_T - K)_+$. The price at
time $t$, $O_t$, is the discounted expected value of this payoff under
the risk-neutral measure $\mathbb{Q}$.

$$O_t = \mathbb{E}^Q_t\left[e^{\left(-\sum_{u=t+1}^T r_u\right)}(S_T - K)_+\right]$$

### Transformation to Excess Returns

To use our log-return model, we must rewrite $S_T$ in terms of $S_t$
and returns. This formula is the same as the one above, just rearranged.

$$O_t = S_t \mathbb{E}^Q_t\left[\left(e^{\left(\sum_{u=t+1}^T (R_u - r_u)\right)} - e^{\left(-\sum_{u=t+1}^T r_u\right)}\frac{K}{S_t}\right)_+\right]$$

This is a key step. We have isolated $S_t$ and reframed the problem.
We now need to find the expected value of an option on the **aggregated
excess return**.

### The Simplified Problem

To make the formula cleaner, we define two new variables.
**Note:** For this simplification, we now assume the risk-free rate $r$
is **deterministic** (constant or at least predictable), just as in the
Black-Scholes world.

- **Aggregated excess return:** $\tilde{R}_{t,T} = \sum_{u=t+1}^T (R_u - r_u)$
- **Adjusted strike (moneyness):** $K_{t,T} = e^{-r(T-t)} \times \frac{K}{S_t}$

This gives the simplified pricing problem:

$$O_t = S_t \mathbb{E}^Q_t\left[\left(e^{\tilde{R}_{t,T}} - K_{t,T}\right)_+\right]$$

### Black-Scholes-Style Decomposition

The expectation of a call payoff can always be split into two parts.
This is the same structure as the Black-Scholes formula
($S_t N(d_1) - K e^{-r(T-t)} N(d_2)$).

$$O_t = S_t \left[\Pi_{1,t,T} - K_{t,T} \Pi_{2,t,T}\right]$$

**Interpretation of Terms:**

- **$\Pi_{2,t,T}$:** This is the risk-neutral probability that the option
  finishes in-the-money. This is the $N(d_2)$ term in Black-Scholes.
- **$\Pi_{1,t,T}$:** This is the "adjusted" probability, also called the
  "stock numeraire" probability. It corresponds to the $N(d_1)$ term in
  Black-Scholes.

Our task is now simple: We just need to find the formulas for $\Pi_1$
and $\Pi_2$ in our SVJ model.

### Computing the Probabilities via Fourier Inversion

In Black-Scholes, $\Pi_1$ and $\Pi_2$ are just the standard normal CDF
($N(\cdot)$). In our complex SVJ model, we don't have a simple CDF.

However, we *do* have the Moment-Generating Function (MGF) of our returns
(from Sec 9). We can use a powerful numerical technique (the **Gil-Pelaez
formula**) to "invert" the MGF and get the probability (the CDF) we need.

We are essentially trading the simple $N(d_1)$/ $N(d_2)$ formulas for two
new formulas that are integrals of our model's MGF.

### Final Option Pricing Formula

Assuming the risk-free rate is deterministic, the option price is:

$$O_t = S_t(\Pi_{1,t,T} - K_{t,T}\Pi_{2,t,T})$$

Where $K_{t,T} = e^{-r(T-t)} \frac{K}{S_t}$, and the two probabilities
are calculated using these integrals:

**1. Probability of Finishing In-the-Money ($\Pi_2$, the $N(d_2)$
equivalent):**

$$\Pi_{2,t,T} = \frac{1}{2} + \frac{1}{\pi}\int_0^{\infty} \text{Re}\left[\frac{1}{\xi i} e^{-i\xi \log K_{t,T}} M^Q_{\tilde{R}_{t,T}|\mathcal{F}_t}(i\xi)\right] d\xi$$

**2. Stock-Numeraire Probability ($\Pi_1$, the $N(d_1)$ equivalent):**

$$\Pi_{1,t,T} = \frac{1}{2} + \frac{1}{\pi}\int_0^{\infty} \text{Re}\left[\frac{1}{\xi i} e^{-i\xi \log K_{t,T}} M^Q_{\tilde{R}_{t,T}|\mathcal{F}_t}(i\xi+1)\right] d\xi$$

---

**Key Insight:**
To price any option, we only need one thing: the conditional **risk-neutral MGF** of the excess
returns ($M^Q_{\tilde{R}_{t,T}|\mathcal{F}_t}(\cdot)$), which our SVJ model provides.

The *only* difference between the $\Pi_1$ and $\Pi_2$ formulas is that $\Pi_1$ evaluates the MGF at $(i\xi + 1)$
while $\Pi_2$ evaluates it at $(i\xi)$. This `+1` shift is the mathematical result of changing the numeraire (measure)
for the $\Pi_1$ calculation.

---

## 11. Exponentially Affine Models

**Why this section?** Section 10 showed that to price any option, we just need the risk-neutral MGF ($M^Q$). The problem
is that for a complex SVJ model, this MGF can be very complicated.

This section defines a "shortcut": a special class of models called
**affine models** where the MGF has a very simple, exponential-linear
form. This makes the integrals in Section 10 *much* easier to solve.

---

### Definition

A model is **exponentially affine** if its log-Moment-Generating Function
(MGF) is *linear* (or "affine") in its state variables.

$$\log M^Q_{\tilde{R}_{t,T}|\mathcal{F}_t}(\xi) = A_{t,T}(\xi) + B_{t,T}(\xi)Y_t + C_{t,T}(\xi)V_t$$

Where:

* $Y_t$, $V_t$ are the state variables. Typically, $Y_t = \log S_t$ (the
  log-price) and $V_t$ is the variance.
* $A, B, C$ are coefficients that depend on $\xi$ and the time horizon $(t, T)$, but *not* on the state
  variables $Y_t, V_t$.

### Example - Heston SVM

The Heston Stochastic Volatility Model is the most famous example of an
affine model.

* $Y_t = \log S_t$
* $V_t$ = instantaneous variance
* The coefficients $A$, $B$, $C$ are found by solving simple recursive
  equations (in discrete time) or Ordinary Differential Equations (ODEs)
  (in continuous time).

### Option Pricing Simplifies To

If our model is affine, we can **directly substitute** the affine MGF
formula into our main pricing integrals ($\Pi_1$ and $\Pi_2$) from
Section 10.

This gives a final pricing formula that just depends on the $A, B, C$
coefficients:

$$\Pi_{j,t,T} = \frac{1}{2} + \frac{1}{\pi}\int_0^{\infty} \text{Re}\left[\frac{1}{\xi i} e^{\left(-i\xi \log K_{t,T} + A_{t,T}(i\xi+j-1) + B_{t,T}(i\xi+j-1)Y_t + C_{t,T}(i\xi+j-1)V_t\right)}\right] d\xi$$

for $j \in \{1, 2\}$.

**Advantage:** We have a "closed-form" solution. We don't need slow
Monte Carlo simulations. We just have to solve the (much faster)
recursive equations for $A, B, C$ and then plug them into this integral.

---

## 12. Risk Management and Hedging

So far, we have only focused on **pricing** a derivative (i.e.,
finding its "fair" value $O_t$ or $\text{Value}_t$).

We now shift topics to **hedging**. Hedging answers the question:
"If I just sold this option for $O_t$, how do I manage my risk so I
don't lose money if the stock moves?" This involves creating a
*replicating portfolio* of cash and the underlying stock that mimics
the option's value.

### Portfolio Structure

We define a **self-financing strategy** that holds two assets:

* $\varphi_t$: cash held (from $t-1$ to $t$)
* $\delta_t$: shares of the risky asset $S$ held during $(t-1, t]$
  (this is the "delta" hedge)

### Portfolio Value at $t$

The value of this hedging portfolio at time $t$, *just before*
rebalancing, is the value from the previous
period ($t-1$) grown forward with interest and dividends.
$$V^{\delta}_t = \varphi_t e^{r_t \Delta} + \delta_t S_t e^{q_t \Delta}$$
Where:

* $r_t$: annualized risk-free rate
* $q_t$: annualized dividend yield
* $\Delta = 1/252$ (daily time step)

### Self-Financing with Transaction Costs

This formula describes the rebalancing at time $t$. The cash for the
*next* period ($\varphi_{t+1}$) plus the cost of the *new* stock position
($\delta_{t+1}S_t$) must equal the portfolio's *current* value
($V^{\delta}_t$), *minus* any transaction costs paid.

$$\varphi_{t+1} + \delta_{t+1}S_t = V^{\delta}_t - \kappa S_t|\delta_{t+1} - \delta_t|$$

where $\kappa$ = proportional transaction cost rate (the cost of trading).

### Hedging Error

At maturity $T$, the hedging error is the difference between the option's
payoff and the final value of our hedge portfolio.

$$t^{\delta}_T = \Psi(S_T) - V^{\delta}_T$$

Where:

* $\Psi(S_T)$ is the option's payoff, e.g., $(S_T - K)_+$.
* $V^{\delta}_T$ is the final value of our hedge.
* This is a loss variable: if $t^{\delta}_T > 0$, we lost money.
  If $t^{\delta}_T < 0$, we made a profit.

### Optimal Hedging Problem

The goal of hedging is to find the strategy $\delta^*$ that minimizes
some risk measure $\rho$ applied to the final
hedging error.

$$\delta^* = \arg\min_{\delta} \rho(t^{\delta}_T)$$

Where $\rho$ is our chosen risk measure.

### Common Risk Measures

**1. Mean Square Error (MSE):**
$$\rho(t^{\delta}_T) = \mathbb{E}[(t^{\delta}_T)^2]$$

* Simple and standard, but it penalizes gains ($t^{\delta}_T < 0$) just
  as much as losses.

**2. Semi Mean-Square Error (SMSE):**
$$\rho(t^{\delta}_T) = \mathbb{E}[(t^{\delta}_T)^2 \mathbb{1}_{\{t^{\delta}_T \geq 0\}}]$$

* More realistic for a hedger, as you *only* care about penalizing losses
  (the actual risk).

**3. Conditional Value-at-Risk (CVaR$_{\alpha}$):**
$$\rho(t^{\delta}_T) = \mathbb{E}[t^{\delta}_T \,|\, t^{\delta}_T \geq \text{VaR}_{\alpha}(t^{\delta}_T)]$$

* Focuses *only* on the "tail risk." It measures the *average* loss in
  the worst-case scenarios (e.g., in the worst 5% of outcomes,
  where $\alpha = 0.95$).

### Key Insights & Implementation Notes

1. **MGF vs Characteristic Function:**
    * The Characteristic Function $\text{CF}(\xi) = \mathbb{E}[e^{i\xi X}]$
      is more robust than the MGF $\text{MGF}(\xi) = \mathbb{E}[e^{\xi X}]$.
    * The MGF may not exist for heavy-tailed distributions (like
      Student's-t), but the CF always does.
    * The formulas in Section 10 are written using the MGF, but they are
      numerically implemented using the CF (which is just the MGF
      evaluated at $i\xi$).

2. **Pricing Only Needs Excess Returns:**
    * It is often simpler to model the excess return ($R - r$) directly,
      rather than modeling $R$ and $r$ as two separate processes.
      This reduces the model's dimensionality.

3. **Convexity Corrections are Essential:**
    * The drift of a log-return ($\alpha$) is *not* the expected
      return ($\mu$).
    * You must always include the correction term (e.g.,
      $-\frac{1}{2}\sigma^2$, plus jump terms) to convert between
      log-drift and expected price. This is true in both the
      $\mathbb{P}$ and $\mathbb{Q}$ worlds.

4. **Risk Premiums Structure:**
    * The diffusive risk premium (for $z_t$ risk) is typically simple:
      $\lambda V$.
    * The jump risk premium (for $J_t$ risk) is more complex and involves
      combinations of the jump's CGF.

5. **Numerical Implementation (Sec 10):**
    * To price an option, you need the conditional risk-neutral MGF
      (or CF).
    * You evaluate it at two points: $i\xi$ (for $\Pi_2$) and $i\xi+1$
      (for $\Pi_1$).
    * You then integrate these functions from $0$ to $\infty$.
    * This integration must be done numerically, typically with
      **adaptive quadrature** (which is more accurate than a fixed grid
      like Simpson's rule).

6. **For Affine Models (Sec 11):**
    * This class of models (like Heston) is popular because the MGF is
      known in closed form.
    * You just need to solve the recursive equations for the $A, B, C$
      coefficients and plug them into the integral.

7. **Transaction Costs Matter (Sec 12):**
    * Including the cost term $\kappa|\delta_{t+1} - \delta_t|$ in the
      hedging problem is critical for realism.
    * It changes the optimal hedge, making it less "active" to avoid
      paying constant trading fees.

8. **Risk Measure Choice (Sec 12):**
    * **MSE** is symmetric and mathematically simple.
    * **SMSE** is asymmetric, which matches a hedger's goal of *only*
      preventing losses.
    * **CVaR** is for "tail risk" and is the standard for managing
      extreme, worst-case scenarios.
