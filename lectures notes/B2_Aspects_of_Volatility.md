# Various Aspects of Volatility - Complete Lecture Notes

Before we can model volatility, we need to understand the tools used
to model random *events*, like market jumps. This section covers the
basic building block: the Poisson process.

## 1. Prerequisites

### 1.1 Poisson Process

**Definition:** A counting process $\{N_t\}_{t\geq 0}$ is a
**Poisson process** of intensity $\lambda$ if:

1. **Independent increments:** For $0 \leq t_1 < t_2 < \cdots < t_n$,
   the number of events in non-overlapping time intervals are
   independent.

2. **Stationarity:** For all $t > 0$ and $h > 0$, the number of events
   $N_{t+h} - N_t$ during $(t, t+h]$ only depends on the interval
   length $h$, not the start time $t$.

3. **Rare events:** In a tiny time slice $h$:
    - The probability of 2 or more events is essentially zero:
      $\mathbb{P}[N_{t+h} - N_t \geq 2] = o(h)$
    - The probability of 1 event is proportional to the time:
      $\mathbb{P}[N_{t+h} - N_t \geq 1] = \lambda h + o(h)$

   Where $o(h)$ is a function that goes to 0 faster than $h$
   (e.g., $h^2$ is $o(h)$, but $\sqrt{h}$ is not).

---

### 1.2 Properties of Poisson Process

These definitions lead to several key properties:

* **Distribution of increments:** The number of events in a time
  interval $N_{t-s}$ follows a Poisson distribution with mean
  $\lambda(t-s)$:
  $$\mathbb{P}(N_{t-s} = n) = \exp(-\lambda(t-s)) \frac{(\lambda(t-s))^n}{n!}$$

* **Inter-arrival times:** The time between two successive events
  follows an exponential distribution with an expectation of
  $\frac{1}{\lambda}$.

* **Time-varying intensity:** If the arrival intensity $\lambda_s$
  is a non-random function of time, the probability of the first
  arrival time is:
  $$\mathbb{P}[\tau_1 \leq t] = 1 - e^{-\int_0^t \lambda_s \, ds}$$

---

### 1.3 Cox Process

This is a key upgrade for finance. What if the event intensity
is *itself* random?

**Extension to stochastic intensity:**

If the arrival intensity is a positive stochastic process
$\{\lambda_t\}$, then the process $N$ is called a **Cox process**.

The probability of the first arrival now involves an expectation:

$$\mathbb{P}[\tau_1 \leq t] = 1 - \mathbb{E}^{\mathbb{P}}\left[e^{-\int_0^t \lambda_s \, ds}\right]$$

**Interpretation:** A Cox process is simply a Poisson process but
with a random, time-varying intensity. This is far more realistic
for finance, as it allows for jump clusters (many jumps in a
crisis, few jumps in calm markets).

---

## 2. Quadratic Variation (QV)

Now that we have a tool for jumps (Cox process), we need a way to
measure *total* volatility.

**Quadratic Variation (QV)** is the *theoretical* measure of total
variation for a price path, including both smooth moves (diffusion)
and discrete jumps.

### 2.1 Definition

**In plain English:** QV is what you get if you sum up all the
tiny, squared price changes over a period, as the time interval
for each change shrinks to zero.

**Formal Definition:**

Let $\{X_t\}_{t\geq 0}$ be a stochastic process. Let
$0 = t_0 < t_1^{(n)} < \cdots < t_n^{(n)} = T$ be a partition
(a set of time steps) of $[0,T]$ that gets infinitely fine.

The **quadratic variation** of $X$ on $[0,T]$ is the limit
of the sum of squared increments:

$$[X]_T = \lim_{n \to \infty} \sum_{i=1}^n \left(X_{t_i^{(n)}} - X_{t_{i-1}^{(n)}}\right)^2$$

---

### 2.2 The Market Model

To measure the QV of an asset, we first need a model for its price.
We model the log-price dynamics with a jump-diffusion SDE:

$$d\log(S_t) = \mu_t \, dt + \sqrt{V_t} \, dW_t^{\mathbb{P}} + dJ_t^{\mathbb{P}}$$

where:

- $W^{\mathbb{P}}$ is a $\mathbb{P}$-Brownian motion (continuous noise)
- $J^{\mathbb{P}}$ is a jump process (discontinuous noise)
- $\mu$ (drift) and $\sqrt{V_t}$ (instantaneous stochastic
  volatility) are predictable processes

**Jump structure:**

The jump process $J_t$ is the sum of all jump sizes ($Y_i$)
up to time $t$:
$$J_t = \sum_{i=1}^{N_t} Y_i$$
where $N_t$ is the Cox process (from Sec 1.3) that counts
the jumps.

---

### 2.3 Quadratic Variation of Jump-Diffusion Process

When we apply the QV definition (Sec 2.1) to our market model
(Sec 2.2), we get a fundamental result:

**Key Result:**

The quadratic variation of the log-price $\log(S_t)$ splits
perfectly into two parts:

$$[\log(S)]_T = \underbrace{\int_0^T V_t \, dt}_{\text{Integrated variance}} + \underbrace{\sum_{i=1}^{N_T} Y_i^2}_{\text{Sum of squared jumps}}$$

**Components:**

- **Integrated variance:** The cumulative effect of all the
  continuous, smooth volatility.
- **Jump contribution:** The cumulative effect of all the
  discrete, sudden price jumps.

**Daily version:**

For a day from $t$ to $t + \tau$:

$$QV_{t,t+\tau} = \int_t^{t+\tau} V_s \, ds + \sum_{i=N_t}^{N_{t+\tau}} Y_i^2$$

This decomposition is fundamental for separating continuous
and discontinuous price movements.

---

## 3. Realized Measures

Quadratic Variation (Sec 2) is theoretical. We can't observe
$V_t$ or the exact jumps directly.

This section introduces **"realized measures,"** which are
*practical estimators* of QV that we can calculate from
high-frequency (intraday) data.

### 3.1 Realized Variance (RV)

**Motivation:**

We want a practical proxy for the theoretical QV.

**Definition:**

First, define an intraday return. If we sample $n$ times
per day (e.g., $n=390$ for 1-minute data), the $i$-th
return is:

$$R_{t+i\frac{\tau}{n}} = \log S_{t+i\frac{\tau}{n}} - \log S_{t+(i-1)\frac{\tau}{n}}$$

The **realized variance (RV)** is simply the sum of these
squared intraday returns:

$$RV_{t,t+\tau}^{(n)} = \sum_{i=1}^n R_{t+i\frac{\tau}{n}}^2$$

---

### 3.2 Relationship to Quadratic Variation

The key insight is that RV is a practical estimator for the
theoretical QV. As the sampling frequency $n$ gets infinitely
large, RV converges to QV:

$$QV_{t,t+\tau} = \lim_{n \to \infty} RV_{t,t+\tau}^{(n)}$$

**Conclusion:** For a large $n$, the realized variance is a
good proxy for the daily quadratic variation.

$$QV_{t,t+\tau} \approx RV_{t,t+\tau}^{(n)}$$

---

### 3.3 Decomposition

By combining the relationships from Sec 2.3 and 3.2, we see
what RV is actually measuring:

$$RV_{t,t+\tau}^{(n)} \approx QV_{t,t+\tau} = \underbrace{\int_t^{t+\tau} V_s \, ds}_{\text{Integrated variance}} + \underbrace{\sum_{i=N_t}^{N_{t+\tau}} Y_i^2}_{\text{Sum of squared jumps}}$$

This means **RV captures both continuous and jump contributions**
to total variability.

---

### 3.4 Bipower Variation (BV)

**Goal:** A problem with RV is that it mixes continuous vol
and jumps. We need a way to separate them. That is the
purpose of Bipower Variation.

**Definition:**

$$BV_{t,t+\tau}^{(n)} = \frac{\pi}{2} \sum_{i=2}^n \left|R_{t+i\frac{\tau}{n}}\right| \left|R_{t+(i-1)\frac{\tau}{n}}\right|$$

**Key Property:**

Bipower Variation (BV) is a consistent estimator of *only*
the continuous part of QV:

$$BV_{t,t+\tau}^{(n)} \xrightarrow{n \to \infty} \int_t^{t+\tau} V_s \, ds$$

**Intuition:** A large jump affects only *one* return $R_i$.
By multiplying *adjacent* returns $|R_i| |R_{i-1}|$, the
impact of that single large jump is minimized. This makes
BV "robust" to jumps.

---

### 3.5 Jump Component Estimation

This gives us a simple way to estimate the jump component.
We know:

1. $RV^{(n)} \approx \text{Total QV (Continuous + Jumps)}$
2. $BV^{(n)} \approx \text{Continuous Part (Integrated Variance)}$

Therefore, the jump part is just the difference:

$$\sum_{i=N_t}^{N_{t+\tau}} Y_i^2 \approx \max\left(RV_{t,t+\tau}^{(n)} - BV_{t,t+\tau}^{(n)}, 0\right)$$

We use $\max(\dots, 0)$ because in the real world,
sampling error can sometimes make $BV > RV$.

---

## 4. Implementation

Theory is one thing, but calculating these measures in practice
is tricky. This section covers the real-world challenges, namely
**"microstructure noise,"** and the solution: **subsampling.**

### 4.1 Notation and Time Conventions

- **Time units:** Time $t$ is measured in years.
- **Trading day:** A day has length $\tau = \frac{1}{252}$ years.
- **Data frequency:** We have 1-minute price data.
- **Market open:** 6.5 hours/day $\to n = 390$ minutes/day.
- **Time between observations:** $\Delta = \frac{1}{252} \cdot \frac{1}{390}$.

**$k$-minute returns:**

- **Time step:** $h = k\Delta$
- **Log-return:** $R_{t+ih} = \log S_{t+ih} - \log S_{t+(i-1)h}$
- **Periods per day:** $n(k) = \lfloor\frac{390}{k}\rfloor$

---

### 4.2 The Microstructure Noise Problem

**The Issue:**

The theory says $RV \to QV$ as $n \to \infty$. This suggests
we should use the highest frequency possible (e.g.,
tick-by-tick data).

**This is wrong!**

**Why?** Real-world prices are not perfect.

1. **Bid-ask bounce:** The price you sample might be a bid
   or an ask. Sampling too fast just measures the
   bid-ask spread, not the true price movement.
2. **Price discretization:** Prices are rounded to the
   nearest cent.

These effects are called **microstructure noise**. At very
high frequencies, this noise dominates the true signal,
and our RV estimator becomes biased and unreliable.

---

### 4.3 Naive Estimators

A "naive" solution is to just use $k$-minute returns
(e.g., $k=5$) instead of 1-minute returns.

**Naive Realized Variance ($k$-min):**
$$RV_{t,t+\tau}^{\text{Naive}(k)} = \sum_{i=1}^{n(k)} R_{t+ih}^2$$

**Naive Bipower Variation ($k$-min):**
$$BV_{t,t+\tau}^{\text{Naive}(k)} = \frac{\pi}{2} \sum_{i=2}^{n(k)} |R_{t+ih}||R_{t+(i-1)h}|$$

**Problem:** This throws away 80% of the data! If we use
5-minute returns, we ignore the data from minutes
1, 2, 3, 4, 6, 7, 8, 9, etc.

---

### 4.4 Subsampling Approach

**Objective:** Use all available 1-minute data without
suffering from microstructure noise.

**Method:**
We can create $k$ different 5-minute grids, each
starting at a different minute.

1. **Create $k$ subgrids:** For $k=5$:
    - Subgrid 0: {5, 10, 15, ...} (returns 1-5, 6-10, ...)
    - Subgrid 1: {6, 11, 16, ...} (returns 2-6, 7-11, ...)
    - Subgrid 2: {7, 12, 17, ...} (returns 3-7, 8-12, ...)
    - Subgrid 3: {8, 13, 18, ...}
    - Subgrid 4: {9, 14, 19, ...}

2. **Compute the naive estimator on each subgrid.**
3. **Average the $k$ estimators together.**

**Subsampling Realized Variance:**
$$RV_{t,t+\tau}^{\text{Subsampling}(k)} = \frac{1}{k} \sum_{j=0}^{k-1} RV_{t+j\Delta, t+\tau}^{\text{Naive}(k)}$$

**Subsampling Bipower Variation:**
$$BV_{t,t+\tau}^{\text{Subsampling}(k)} = \frac{1}{k} \sum_{j=0}^{k-1} BV_{t+j\Delta, t+\tau}^{\text{Naive}(k)}$$

**Advantages:**

- Uses all available data (no information loss).
- Reduces the impact of microstructure noise by averaging.
- Provides more robust and efficient estimates.

**Practical Recommendation:** Use $k=5$ (5-minute intervals)
as a good balance between avoiding noise (large $k$)
and having enough data points (small $k$).

---

## 5. Implied Volatility (IV)

So far, all our measures (RV, BV) have been
**backward-looking** (historical). We now turn to
**forward-looking** measures, which are derived from
option prices.

The most fundamental is **Implied Volatility (IV)**.

### 5.1 Definition

**Implied Volatility** $IV_{K,\tau}$ is the *single* volatility
number that, when you plug it into the Black-Scholes
option pricing formula, makes the formula's price
equal the *observed market price* $C_{K,\tau}^{obs}$.

It is the $\sigma$ that solves this equation:
$$C_{K,\tau}^{obs} = \text{BlackScholes}(S, K, \tau, r, q, \sigma=IV_{K,\tau})$$

---

### 5.2 Interpretation

- **Forward-looking:** IV is the market's *expectation*
  of volatility between now and the option's expiry.
- **Risk-Neutral:** It is a "risk-neutral" measure
  (under $\mathbb{Q}$), not a "real-world" one
  (under $\mathbb{P}$). It includes a risk premium.
- **Not a validation of Black-Scholes:** The fact
  that different strikes $K$ have different IVs
  (the "volatility smile") *proves* the Black-Scholes
  model is wrong.
- **A Language, Not a Model:** IV is simply the
  *lingua franca* of the options market. Traders quote
  IVs, not prices, because it's an easier-to-compare
  number.

### 5.3 Put Options

An analogous IV can be backed out using the
Black-Scholes put formula. Put-call parity ensures
these IVs are consistent.

---

## 6. VIX Index

IV (Sec 5) gives you a volatility for *one* strike
and *one* maturity. The **VIX Index** is an innovation
that combines a whole *strip* of options to create a
*single* measure of 30-day expected market volatility.

### 6.1 The Carr-Madan Formula

To build the VIX, we need a tool that lets us
replicate *any* payoff using a portfolio of options.
This is the **Carr-Madan formula**.

**Statement:**
It states that the value of any derivative with
payoff $f(S_\tau)$ can be replicated by a static
position in bonds, futures, and a continuum of
out-of-the-money puts and calls.

**Interpretation:** This formula provides a "recipe"
to build any payoff we want. For the VIX, we want
to build a payoff that equals future variance.

---

### 6.2 VIX - Theoretical Foundation

**Motivation:**
The VIX is designed to be the "expected integrated
variance" under the risk-neutral measure.

The VIX is built on this key theoretical relationship,
which connects expected variance to the expected log-return
(this relationship is derived using Itô's formula, which
we omit):

$$\boxed{\frac{1}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\int_0^\tau V_t\,dt\right] = -\frac{2}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\ln\frac{F_{t,\tau}}{F_{0,\tau}}\right]}$$

This is the **theoretical foundation of the VIX**. It
shows that "expected variance" (left side) is equal
to an "expected log-payoff" (right side).

---

### 6.3 VIX Construction Using Carr-Madan

The theoretical formula (Sec 6.2) involves an
*expectation*, which we can't observe. The
Carr-Madan formula (Sec 6.1) gives us a practical
way to *replicate* this expectation using observable
option prices.

We apply the Carr-Madan formula for the specific
payoff $f(F) = -\frac{2}{\tau}\ln\frac{F}{F_{0,\tau}}$.
This gives the continuous formula for the VIX squared:

**Continuous formula:**
$$VIX^2 = \frac{2}{T}\left[\int_0^{F_{0,\tau}} \frac{1}{K^2}P(K,\tau)\,dK + \int_{F_{0,\tau}}^\infty \frac{1}{K^2}C(K,\tau)\,dK\right]$$

---

### 6.4 Discretized VIX Formula

**Practical implementation:**
In reality, we don't have a *continuum* of options,
just a discrete set of strikes $K_i$. We can
approximate the integral using a sum
(the trapezoidal rule).

This gives the practical, discretized formula for VIX:

$$\boxed{VIX^2 \approx \sum_{i} \frac{2}{T} \frac{\Delta K_i}{K_i^2} \times \text{Price}(K_i)}$$

Where $\text{Price}(K_i)$ is the price of an
out-of-the-money option (put or call) at strike $K_i$,
and $\Delta K_i$ is the spacing between strikes.

**Key features:**

- **Uses out-of-the-money options:** It uses OTM
  puts for $K < F$ and OTM calls for $K > F$.
- **Model-free:** This calculation does *not* use
  the Black-Scholes model at all.
- **Observable:** Everything in the formula (option
  prices, strikes, maturity) is directly observable
  in the market.

---

### 6.5 VIX Properties

- **Time horizon:** VIX is quoted for a
  constant 30-day horizon ($\tau = 30/365$).
  This is achieved by interpolating between the
  two nearest option expirations.
- **Interpretation:** VIX measures the
  *risk-neutral expected integrated variance*
  over the next 30 days.
- **Assumption:** The derivation assumes no jumps
  (a pure diffusion framework).
- **"Fear Index":** It is often called the
  "fear index" because it rises sharply
  during market turmoil and investor panic.

---

## 7. Comprehensive Summary

This section pulls everything together, creating a
taxonomy to compare all the different volatility
measures we've discussed.

### 7.1 Volatility Measures Taxonomy

| Measure                                      | Formula/Definition                              | Measure      | Direction     | Observable? | Captures                          |
|:---------------------------------------------|:------------------------------------------------|:-------------|:--------------|:------------|:----------------------------------|
| **Inst. Variance** $V_t$                     | From SDE $d\log S_t = \dots$                    | $\mathbb{P}$ | Point-in-time | No          | Theoretical uncertainty           |
| **Integ. Variance** $\int_t^{t+\tau} V_s ds$ | Integral of $V_s$                               | $\mathbb{P}$ | Backward      | No          | Cumulative continuous vol         |
| **Quad. Variation** $QV_{t,t+\tau}$          | $\int V_s ds + \sum Y_i^2$                      | $\mathbb{P}$ | Backward      | No          | Total vol (diffusion + jumps)     |
| **Realized Var.** $RV_{t,t+\tau}$            | $\sum R_i^2$                                    | $\mathbb{P}$ | Backward      | Yes         | Proxy for QV (total vol)          |
| **Bipower Var.** $BV_{t,t+\tau}$             | $\sum \|R_i\| \|R_{i-1}\|$                      | $\mathbb{P}$ | Backward      | Yes         | Proxy for Integ. Var (continuous) |
| **Implied Vol.** $IV_{K,\tau}$               | Invert Black-Scholes                            | $\mathbb{Q}$ | Forward       | Yes         | Risk-neutral vol for one option   |
| **VIX**                                      | $\sum \frac{\Delta K}{K^2} \times \text{Price}$ | $\mathbb{Q}$ | Forward       | Yes         | 30-day risk-neutral expected vol  |

---

### 7.2 Key Relationships

**Under $\mathbb{P}$ measure (Historical):**

$$\underbrace{V_t}_{\text{Instantaneous}} \xrightarrow{\text{Integrate}} \underbrace{\int_t^{t+\tau} V_s \, ds}_{\text{Integrated Variance}} \subset \underbrace{QV_{t,t+\tau}}_{\text{+ Jumps}}$$

$$\underbrace{BV_{t,t+\tau}^{(n)}}_{\text{Observable}} \xrightarrow{n \to \infty} \int_t^{t+\tau} V_s \, ds \quad \text{(Jump-Robust)}$$

$$\underbrace{RV_{t,t+\tau}^{(n)}}_{\text{Observable}} \xrightarrow{n \to \infty} QV_{t,t+\tau} \quad \text{(Includes Jumps)}$$

**Jump Estimation:**
$$\text{Jump Variance} \approx \max(RV - BV, 0)$$

**Under $\mathbb{Q}$ measure (Forward-Looking):**
$$VIX^2(\tau) \approx \frac{1}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\int_0^\tau V_t \, dt\right]$$

**$\mathbb{P}$ vs $\mathbb{Q}$:**
Realized measures (RV, BV) and Implied measures (IV, VIX)
are **not** the same. They measure different things
(real-world vs. risk-neutral) and can diverge
significantly due to the volatility risk premium.

---

### 7.3 Practical Implementation Summary

**For Realized Variance:**

1. Get high-frequency (e.g., 1-minute) price data.
2. Use **subsampling** with 5-minute intervals to
   avoid microstructure noise.
3. Compute $RV^{\text{Subsampling}(5)}$ and
   $BV^{\text{Subsampling}(5)}$.
4. Estimate jumps: $\max(RV - BV, 0)$.

**For VIX:**

1. Get a strip of OTM put and call prices for the
   two expirations bracketing 30 days.
2. Apply the VIX formula (Sec 6.4) to each
   expiration.
3. Linearly interpolate the two resulting $VIX^2$
   values to get the 30-day $VIX^2$.
4. Take the square root: $VIX = \sqrt{VIX^2}$.

---

### 7.4 Important Distinctions

- **Historical (RV, BV):** What *did* happen?
  Based on realized price paths.
- **Forward-looking (IV, VIX):** What *does the
  market expect* to happen? Based on option prices.

- **Physical $\mathbb{P}$ (RV, BV):** Real-world probabilities.
  Used for risk management and forecasting.
- **Risk-neutral $\mathbb{Q}$ (IV, VIX):** Market-implied
  probabilities (includes risk premiums). Used for pricing.

- **Continuous (BV):** Only the smooth, diffusive component.
- **Total (RV):** Both diffusive and jump components.

---

### 7.5 Why This Matters

1. **Risk Management:** Use RV to measure historical
   exposure; use VIX to hedge future exposure.
2. **Volatility Trading:** Variance swaps settle on
   RV; VIX futures trade on the VIX index.
3. **Model Calibration:** Use $RV - BV$ to calibrate
   jump models; use BV for diffusion models.
4. **Market Microstructure:** Subsampling is
   *essential* for any practical work with
   high-frequency data.

---

## 8. Mathematical Foundations Summary

This final section provides a brief reference for the
core mathematical theorems that underpin the concepts
in these notes.

### 8.1 Key Stochastic Calculus Results

**Itô's formula (used for VIX derivation):**
$$d(f(X_t)) = f'(X_t)dX_t + \frac{1}{2}f''(X_t)d[X]_t$$

**Quadratic variation of Brownian motion:**
$$[W]_t = t$$

**Quadratic variation of jump process:**
$$[J]_t = \sum_{i=1}^{N_t} (\Delta J_i)^2 = \sum_{i=1}^{N_t} Y_i^2$$

---

### 8.2 Important Limits

$$\lim_{n \to \infty} \sum_{i=1}^n (X_{t_i} - X_{t_{i-1}})^2 = [X]_T \quad \text{(in probability)}$$

This is *why* high-frequency sampling (large $n$)
theoretically works for estimating QV, (and why
RV is a good proxy).

---

### 8.3 Convergence Results

**RV convergence:**
$$RV_{t,t+\tau}^{(n)} \xrightarrow{p} QV_{t,t+\tau} \quad \text{as } n \to \infty$$

**BV convergence:**
$$BV_{t,t+\tau}^{(n)} \xrightarrow{p} \int_t^{t+\tau} V_s \, ds \quad \text{as } n \to \infty$$

where $\xrightarrow{p}$ denotes convergence in probability.

