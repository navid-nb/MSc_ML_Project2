# Various Aspects of Volatility - Complete Lecture Notes

## 1. Prerequisites

### 1.1 Poisson Process

**Definition:** A counting process $\{N_t\}_{t\geq 0}$ is a **Poisson process** of intensity $\lambda$ if:

1. **Independent increments:** For $0 \leq t_1 < t_2 < \cdots < t_n$, the random variables $N_{t_2} - N_{t_1}, N_{t_3} - N_{t_2}, \ldots, N_{t_n} - N_{t_{n-1}}$ are independent.

2. **Stationarity:** For all $t > 0$ and $h > 0$, the number $N_{t+h} - N_t$ of events occurring during $(t, t+h]$ doesn't depend on $t$ and only depends on the time interval length $h$.

3. **Rare events:**
   - $\mathbb{P}[N_{t+h} - N_t \geq 2] = o(h)$
   - $\mathbb{P}[N_{t+h} - N_t \geq 1] = \lambda h + o(h)$

   where $o(h)$ is a function that tends to 0 faster than $h$: 
   $$\lim_{h \to 0} \frac{f(h)}{h} = 0$$

**Note:** $h^2$ is $o(h)$ but $\sqrt{h}$ is not.

---

### 1.2 Properties of Poisson Process

From these three defining properties:

**Distribution of increments:** $N_{t-s}$ has a Poisson distribution with mean $\lambda(t-s)$:

$$\mathbb{P}(N_{t-s} = n) = \exp(-\lambda(t-s)) \frac{(\lambda(t-s))^n}{n!}$$

**Inter-arrival times:** The time between two successive events follows an exponential distribution with expectation $\frac{1}{\lambda}$.

**First arrival time:** Let $\tau_0 = 0$ and $\tau_n$ be the arrival time of the $n$-th event. For $t > 0$:

$$\mathbb{P}[\tau_n - \tau_{n-1} \leq t] = 1 - e^{-\lambda t}$$

**Time-varying intensity:** If the arrival intensity is a deterministic function of time:

$$\mathbb{P}[\tau_1 \leq t] = 1 - e^{-\int_0^t \lambda_s \, ds}$$

---

### 1.3 Cox Process

**Extension to stochastic intensity:**

If the arrival intensity is a positive stochastic process $\{\lambda_t\}$, then:

$$\mathbb{P}[\tau_1 \leq t] = 1 - \mathbb{E}^{\mathbb{P}}\left[e^{-\int_0^t \lambda_s \, ds}\right]$$

In this case, $N$ is called a **Cox process**.

**Interpretation:** A Cox process is a Poisson process with stochastic intensity, allowing for time-varying and random arrival rates. This is used to model fewer but more relevant jumps in financial markets.

---

## 2. Quadratic Variation (QV)

### 2.1 Definition

**Formal Definition:**

Let $\{X_t\}_{t\geq 0}$ be a stochastic process on $(\Omega, \mathcal{F}, \mathbb{P})$ and $0 = t_0 < t_1^{(n)} < \cdots < t_n^{(n)} = T$ be a partition of $[0,T]$ such that:

$$\lim_{n \to \infty} \max_{i \in \{1,2,\ldots,n\}} |t_i^{(n)} - t_{i-1}^{(n)}| = 0$$

A particular case is equally spaced discretization: $t_i^{(n)} = iT/n$.

The **quadratic variation** of $X$ on $[0,T]$ is, if the limit exists:

$$[X]_T = \lim_{n \to \infty} \sum_{i=1}^n \left(X_{t_i^{(n)}} - X_{t_{i-1}^{(n)}}\right)^2$$

---

### 2.2 The Market Model

The log-price dynamics of an asset is characterized by a stochastic differential equation:

$$d\log(S_t) = \mu_t \, dt + \sqrt{V_t} \, dW_t^{\mathbb{P}} + dJ_t^{\mathbb{P}}$$

where:

- $W^{\mathbb{P}}$ is a $\mathbb{P}$-Brownian motion
- $J^{\mathbb{P}}$ is a jump process
- $\mu$ (drift) and $\sqrt{V_t}$ (instantaneous stochastic volatility) are predictable processes

**Jump structure:**

$$J_t = \sum_{i=1}^{N_t} Y_i$$

where:

- The counting process $N$ is a Cox process (Poisson process with stochastic intensity $\{\lambda_t\}$)
- $\{Y_i\}_{i \in \mathbb{N}}$ are the jump sizes

**Rationale for Cox process:** Using Cox instead of Poisson allows for fewer jumps, but more relevant ones that better capture market dynamics.

---

### 2.3 Quadratic Variation of Jump-Diffusion Process

**Key Result:**

The quadratic variation of $\log(S_t)$ is:

$$[\log(S)]_T = \underbrace{\int_0^T V_t \, dt}_{\text{Integrated variance}} + \underbrace{\sum_{i=1}^{N_T} Y_i^2}_{\text{Sum of squared jumps}}$$

**Components:**

- **Integrated variance:** $\int_0^T V_t \, dt$ - captures the cumulative effect of continuous volatility
- **Jump contribution:** $\sum_{i=1}^{N_T} Y_i^2$ - captures the discrete jumps in prices

**Daily version:**

For a day starting at $t$ and ending at $t + \tau$:

$$QV_{t,t+\tau} = [\log(S)]_{t+\tau} - [\log(S)]_t = \int_t^{t+\tau} V_s \, ds + \sum_{i=N_t}^{N_{t+\tau}} Y_i^2$$

This decomposition is fundamental for separating continuous and discontinuous price movements.

---

## 3. Realized Measures

### 3.1 Realized Variance (RV)

**Motivation:**

Barndorff-Nielsen and Shephard propose using RV as a proxy for the quadratic variation of a semi-martingale.

**Definition:**

Let:

$$R_{t+i\frac{\tau}{n}} = \log S_{t+i\frac{\tau}{n}} - \log S_{t+(i-1)\frac{\tau}{n}}$$

be an intraday return.

The **realized variance** is:

$$RV_{t,t+\tau}^{(n)} = \sum_{i=1}^n R_{t+i\frac{\tau}{n}}^2$$

where:

- $\tau = \frac{1}{252}$ is the length (in years) of a business day
- $n$ is the number of periods per day

**Common frequencies:**

- $n = 390$ if returns are calculated every minute (6.5 hours × 60 minutes)
- $n = 78$ if sampling every 5 minutes

---

### 3.2 Relationship to Quadratic Variation

The daily quadratic variation satisfies:

$$\begin{align}
QV_{t,t+\tau} &= [\log(S)]_{t+\tau} - [\log(S)]_t \\
&= \lim_{n \to \infty} \sum_{i=1}^n \left(\log S_{t+i\frac{\tau}{n}} - \log S_{t+(i-1)\frac{\tau}{n}}\right)^2 \\
&= \lim_{n \to \infty} \sum_{i=1}^n R_{t+i\frac{\tau}{n}}^2 \\
&\approx RV_{t,t+\tau}^{(n)}
\end{align}$$

**Conclusion:** For a given $n \in \mathbb{N}$, the realized variance is a proxy for the daily quadratic variation.

---

### 3.3 Decomposition

Combining with the QV decomposition:

$$QV_{t,t+\tau} = \underbrace{\int_t^{t+\tau} V_s \, ds}_{\text{Integrated variance}} + \underbrace{\sum_{i=N_t}^{N_{t+\tau}} Y_i^2}_{\text{Sum of squared jumps}} \approx RV_{t,t+\tau}^{(n)}$$

This means RV captures both continuous and jump contributions to total variability.

---

### 3.4 Bipower Variation (BV)

**Purpose:** Separate the continuous component from jumps.

**Definition:**

$$BV_{t,t+\tau}^{(n)} = \frac{\pi}{2} \sum_{i=2}^n \left|R_{t+i\frac{\tau}{n}}\right| \left|R_{t+(i-1)\frac{\tau}{n}}\right|$$

**Key Property:**

Barndorff-Nielsen and Shephard (2006) show that BV is a consistent estimator of the continuous part of QV:

$$BV_{t,t+\tau}^{(n)} \xrightarrow{n \to \infty} \int_t^{t+\tau} V_s \, ds$$

**Intuition:** By taking products of consecutive absolute returns rather than squared returns, BV is less sensitive to large jumps (which appear in only one return), making it robust to jump contamination.

---

### 3.5 Jump Component Estimation

From the decomposition:

$$QV_{t,t+\tau} = \underbrace{\int_t^{t+\tau} V_t \, dt}_{\approx BV_{t,t+\tau}^{(n)}} + \underbrace{\sum_{i=N_t}^{N_{t+\tau}} Y_i^2}_{\text{Jump component}} \approx RV_{t,t+\tau}^{(n)}$$

**In theory:** $RV_{t,t+\tau}^{(n)} > BV_{t,t+\tau}^{(n)}$

**In practice:** This doesn't always hold due to estimation error. Therefore:

$$\sum_{i=N_t}^{N_{t+\tau}} Y_i^2 \approx \max\left(RV_{t,t+\tau}^{(n)} - BV_{t,t+\tau}^{(n)}, 0\right)$$

This provides an estimate of the total jump variation over the period.

---

## 4. Implementation

### 4.1 Notation and Time Conventions

- **Time units:** Time is measured in years
- **Trading day:** The day starts at $t$ and ends at $t + \tau$ where $\tau = \frac{1}{252}$ (252 business days per year)
- **Data frequency:** The dataset contains the last traded price at each minute
- **Market open:** 6.5 hours per day → $n = 6.5 \times 60 = 390$ minutes per business day
- **Time between consecutive observations:** $\Delta = \frac{1}{252} \cdot \frac{1}{390}$

**$k$-minute returns:** For returns sampled every $k$ minutes:

- **Time step:** $h = k\Delta$
- **Log-return for $i$-th period:** $R_{t+ih} = \log S_{t+ih} - \log S_{t+(i-1)h}$
- **Number of periods per day:** $n(k) = \lfloor\frac{390}{k}\rfloor$

---

### 4.2 The Microstructure Noise Problem

**The Issue:**

The theoretical result states:

$$QV_{t,t+\tau} = \lim_{n \to \infty} RV_{t,t+\tau}^{(n)}$$

One might think: "Use $n$ as large as possible for better estimates."

**This is wrong!**

**Why?**

1. **Bid-ask bounce:** There is no single "THE price" - there's a bid price, ask price, and the entire limit order book structure. If we sample at very high frequency, RV becomes a sum of many squared $\log(\text{bid}/\text{ask})$ ratios, which increases artificially with $n$.

2. **Price discretization:** Traded prices cannot take a continuum of values - they are rounded numbers (e.g., to the nearest cent). The traded price is only approximately described by the continuous jump-diffusion model.

These effects are called **microstructure noise**.

---

### 4.3 Naive Estimators

Let $n(k) = \lfloor\frac{390}{k}\rfloor$ be the number of $k$-minute periods during a day.

**Naive Realized Variance:**

$$RV_{t,t+\tau}^{\text{Naive}(k)} = \sum_{i=1}^{n(k)} R_{t+ih}^2$$

**Naive Bipower Variation:**

$$BV_{t,t+\tau}^{\text{Naive}(k)} = \frac{\pi}{2} \sum_{i=2}^{n(k)} |R_{t+ih}||R_{t+(i-1)h}|$$

where $h = k\Delta$.

**Problem:** These estimators throw away data. For example, with $k=5$, we use only 20% of available observations.

---

### 4.4 Subsampling Approach

**Objective:** Use all available data without suffering from microstructure noise.

**Method:**

1. **Create multiple subgrids:** For $k=5$ (5-minute returns), there are five 5-minute subgrids:
   - Subgrid 0: $\{5, 10, 15, \ldots, 390\}$
   - Subgrid 1: $\{6, 11, 16, \ldots, 386\}$
   - Subgrid 2: $\{7, 12, 17, \ldots, 387\}$
   - Subgrid 3: $\{8, 13, 18, \ldots, 388\}$
   - Subgrid 4: $\{9, 14, 19, \ldots, 389\}$

2. **Compute naive estimator on each subgrid**
3. **Average across all subgrids**

**Subsampling Realized Variance:**

$$RV_{t,t+\tau}^{\text{Subsampling}(k)} = \frac{1}{k} \sum_{j=0}^{k-1} RV_{t+j\Delta, t+\tau}^{\text{Naive}(k)}$$

**Subsampling Bipower Variation:**

$$BV_{t,t+\tau}^{\text{Subsampling}(k)} = \frac{1}{k} \sum_{j=0}^{k-1} BV_{t+j\Delta, t+\tau}^{\text{Naive}(k)}$$

**Advantages:**

- Uses all available data (no information loss)
- Reduces the impact of microstructure noise by averaging
- More robust estimates compared to naive approach

**Practical Recommendation:** Use $k=5$ (5-minute returns) as this provides a good balance between:
- Avoiding microstructure noise (not too small $k$)
- Maintaining sufficient observations (not too large $k$)

---

## 5. Implied Volatility (IV)

### 5.1 Definition

**Implied Volatility** $IV_{K,\tau}$ is the volatility level that, when plugged into the Black-Scholes call price formula, matches the observed market price $C_{K,\tau}^{obs}$:

$$C_{K,\tau}^{obs} = e^{-r\tau}F_{t,\tau}\left[\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} + \frac{IV_{K,\tau}^2}{2}\tau}{IV_{K,\tau}\sqrt{\tau}}\right) - \frac{K}{F_{t,\tau}}\Phi\left(\frac{\ln\frac{F_{t,\tau}}{K} - \frac{IV_{K,\tau}^2}{2}\tau}{IV_{K,\tau}\sqrt{\tau}}\right)\right]$$

where:

- $\Phi$ is the cumulative distribution function of a standard normal random variable
- $F_{t,\tau} = \exp\left(-\int_t^{t+\tau}(r_u - q_u)\,du\right)$ is the forward price
- $K$ is the strike price
- $\tau$ is the time-to-maturity
- $r$ and $q$ are the annualized spot rate and dividend rate

---

### 5.2 Interpretation

**Forward-looking measure:** IV is a measure of the risk-neutral forward-looking variability in returns over the lifetime of the option.

**Not validation of Black-Scholes:** IV is NOT an acknowledgment of the validity of the Black-Scholes formula. If it were, IV wouldn't vary with strike price $K$ or time-to-maturity $\tau$.

**Why is it useful?**

1. **Bijective relationship:** There is a one-to-one relationship between IV and option prices (for positive volatility)
2. **Comparable magnitudes:** Unlike option prices (which vary significantly with moneyness), IV remains of the same order of magnitude across the entire surface $(K, \tau)$
3. **Industry standard:** It is the lingua franca of option markets - traders quote IVs, not prices

---

### 5.3 Put Options

An analogous measure can be derived for put options using the Black-Scholes put formula.

Put-call parity ensures consistency between call and put IVs for the same strike and maturity.

---

## 6. VIX Index

### 6.1 The Carr-Madan Formula

**Statement:**

For a twice-differentiable payoff function $f$ and strike level $k$:

$$\mathbb{E}^{\mathbb{Q}}[e^{-r\tau}f(S_\tau)] = f(k)e^{-r\tau} + f'(k)[C(k,\tau) - P(k,\tau)] + \int_0^k f''(K)P(K,\tau)\,dK + \int_k^\infty f''(K)C(K,\tau)\,dK$$

where $C(K,\tau)$ and $P(K,\tau)$ are call and put prices with strike $K$ and maturity $\tau$.

**Put-call parity:**

$$C(K,\tau) - P(K,\tau) = S_0 - Ke^{-r\tau}$$

Setting $k = F_{0,\tau} = e^{r\tau}S_0$ (the futures price), the second term vanishes.

**Interpretation:** Any derivative with payoff $f(S_\tau)$ can be hedged using:
- A continuum of put options (for $K < k$)
- A continuum of call options (for $K > k$)

This is static hedging using infinitely many options.

---

### 6.2 VIX - Historical Perspective

**Motivation:**

In a diffusion framework, the forward price satisfies:

$$dF_{t,\tau} = \sqrt{V_t}F_{t,\tau}\,dW_t^{\mathbb{Q}}$$

Applying Itô's formula to $\ln F_{t,\tau}$:

$$d\ln F_{t,\tau} = \frac{1}{F_{t,\tau}}dF_{t,\tau} - \frac{1}{2}\frac{1}{F_{t,\tau}^2}V_tF_{t,\tau}^2\,dt = \sqrt{V_t}\,dW_t^{\mathbb{Q}} - \frac{1}{2}V_t\,dt$$

Integrating from $0$ to $\tau$:

$$\ln\frac{F_{t,\tau}}{F_{t,0}} = \int_0^\tau \sqrt{V_s}\,dW_s^{\mathbb{Q}} - \frac{1}{2}\int_0^\tau V_s\,ds$$

Taking expectations under $\mathbb{Q}$ (the martingale term vanishes):

$$\mathbb{E}^{\mathbb{Q}}\left[\ln\frac{F_{t,\tau}}{F_{0,\tau}}\right] = -\frac{1}{2}\mathbb{E}^{\mathbb{Q}}\left[\int_0^\tau V_s\,ds\right]$$

Rearranging:

$$\boxed{\frac{1}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\int_0^\tau V_t\,dt\right] = -\frac{2}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\ln\frac{F_{t,\tau}}{F_{0,\tau}}\right]}$$

This is the **theoretical foundation of the VIX**!

---

### 6.3 VIX Construction Using Carr-Madan

Apply Carr-Madan formula with:

$$f(F) = -\frac{2}{\tau}\ln\frac{F}{F_{0,\tau}}$$

Then:
- $f'(F) = -\frac{2}{\tau}\frac{1}{F}$
- $f''(F) = \frac{2}{\tau}\frac{1}{F^2}$

**Continuous formula:**

$$VIX^2 = \mathbb{E}^{\mathbb{Q}}\left[e^{-r\tau}\left(-\frac{2}{T}\ln\frac{S_\tau}{F_{0,\tau}}\right)\right] = \frac{2}{T}\left[\int_0^{F_{0,\tau}} \frac{1}{K^2}P(K,\tau)\,dK + \int_{F_{0,\tau}}^\infty \frac{1}{K^2}C(K,\tau)\,dK\right]$$

---

### 6.4 Discretized VIX Formula

**Practical implementation:**

Let $K_1 < K_2 < \cdots < K_j < F_{0,\tau} < K_{j+1} < \cdots < K_n$ be the available strike prices.

Using the trapezoidal rule for numerical integration:

$$\boxed{VIX^2 \approx \frac{2}{T}\frac{1}{K_1^2}P(K_1,\tau)\frac{K_2-K_1}{2}}$$

$$\boxed{+ \sum_{i=2}^{j-1}\frac{2}{T}\frac{1}{K_i^2}P(K_i,\tau)\frac{\Delta K_i}{2}}$$

$$\boxed{+ \sum_{i=j+1}^{n-1}\frac{2}{T}\frac{1}{K_i^2}C(K_i,\tau)\frac{\Delta K_i}{2}}$$

$$\boxed{+ \frac{2}{T}\frac{1}{K_n^2}C(K_n,\tau)\frac{K_n - K_{n-1}}{2}}$$

where $\Delta K_i = K_{i+1} - K_{i-1}$.

**Key features:**

- **Uses out-of-the-money options:**
  - Put options for $K < F_{0,\tau}$ (in-the-money calls replaced by OTM puts via put-call parity)
  - Call options for $K > F_{0,\tau}$ (in-the-money puts replaced by OTM calls)

- **Model-free:** Requires no parametric model assumptions beyond smoothness
- **Observable:** Everything needed (option prices, strikes, maturity) is directly observable

---

### 6.5 VIX Properties

**Time horizon:**

- VIX is typically computed for $\tau = \frac{30}{365}$ (30-day horizon)
- For any day $t$: $VIX_t(\tau) = \sqrt{VIX_t^2(\tau)}$

**Multiple horizons:**

- VIX indices now exist for various horizons (9-day, 3-month, etc.)
- For horizons without traded options, VIX is obtained by linear interpolation between the two nearest traded maturities: $\tau_1 \leq \tau \leq \tau_2$

**Interpretation:**

- VIX measures expected integrated variance under the risk-neutral measure $\mathbb{Q}$
- It is a forward-looking volatility measure
- **Assumption:** No jumps in the underlying return process (diffusion framework)
- Often called the **"fear index"** - it rises during market turmoil

---

## 7. Comprehensive Summary

### 7.1 Volatility Measures Taxonomy

| Measure | Formula/Definition | Probability Measure | Direction | Observable? | Captures |
|---------|-------------------|---------------------|-----------|-------------|----------|
| **Instantaneous Variance** $V_t$ | From SDE: $d\log S_t = \mu_t dt + \sqrt{V_t}dW_t + dJ_t$ | $\mathbb{P}$ (physical) | Point-in-time | No | Modeler's instantaneous uncertainty |
| **Integrated Variance** $\int_t^{t+\tau} V_s \, ds$ | Integral of instantaneous variance | $\mathbb{P}$ | Backward | No | Cumulative continuous variability |
| **Quadratic Variation** $QV_{t,t+\tau}$ | $\int_t^{t+\tau} V_s \, ds + \sum_{i=N_t}^{N_{t+\tau}} Y_i^2$ | $\mathbb{P}$ | Backward | No | Total variability (diffusion + jumps) |
| **Realized Variance** $RV_{t,t+\tau}$ | $\sum_{i=1}^n R_{t+i\tau/n}^2$ | $\mathbb{P}$ | Backward | Yes | Proxy for QV from high-frequency data |
| **Bipower Variation** $BV_{t,t+\tau}$ | $\frac{\pi}{2}\sum_{i=2}^n \|R_{t+i\tau/n}\| \|R_{t+(i-1)\tau/n}\|$ | $\mathbb{P}$ | Backward | Yes | Continuous component (jump-robust) |
| **Implied Volatility** $IV_{K,\tau}$ | Invert Black-Scholes: $C^{obs} = BS(IV)$ | $\mathbb{Q}$ (risk-neutral) | Forward | Yes | Risk-neutral forward volatility |
| **VIX** | $VIX^2 = \sum \frac{2}{T K_i^2} \times$ (option prices) $\times \Delta K_i$ | $\mathbb{Q}$ | Forward | Yes | 30-day expected risk-neutral variance |

---

### 7.2 Key Relationships

**Under $\mathbb{P}$ measure:**

$$\underbrace{V_t}_{\text{Instantaneous}} \xrightarrow{\text{integrate}} \underbrace{\int_t^{t+\tau} V_s \, ds}_{\text{Integrated Variance}} \subset \underbrace{QV_{t,t+\tau}}_{\text{+ Jumps}}$$

$$\underbrace{BV_{t,t+\tau}^{(n)}}_{\text{Observable}} \xrightarrow{n \to \infty} \int_t^{t+\tau} V_s \, ds \quad \text{(jump-robust)}$$

$$\underbrace{RV_{t,t+\tau}^{(n)}}_{\text{Observable}} \xrightarrow{n \to \infty} QV_{t,t+\tau} \quad \text{(includes jumps)}$$

**Jump estimation:**

$$\text{Jump Variance} \approx \max(RV - BV, 0)$$

**Under $\mathbb{Q}$ measure:**

$$VIX^2(\tau) \approx \frac{1}{\tau}\mathbb{E}^{\mathbb{Q}}\left[\int_0^\tau V_t \, dt\right]$$

**$\mathbb{P}$ vs $\mathbb{Q}$:**

- **Realized measures (RV, BV):** Based on historical high-frequency returns under physical measure
- **Implied measures (IV, VIX):** Based on current option prices under risk-neutral measure
- They measure different things and can diverge significantly!

---

### 7.3 Practical Implementation Summary

**For Realized Variance:**

1. Collect high-frequency price data (e.g., 1-minute returns)
2. Use subsampling with 5-minute intervals to avoid microstructure noise
3. Compute $RV^{\text{Subsampling}(5)}$ and $BV^{\text{Subsampling}(5)}$
4. Estimate jumps: $\max(RV - BV, 0)$

**For VIX:**

1. Collect out-of-the-money put and call prices for 30-day maturity
2. Weight by $\frac{2}{T K_i^2} \times \Delta K_i$
3. Sum across all strikes
4. Take square root: $VIX = \sqrt{VIX^2}$

---

### 7.4 Important Distinctions

**Historical vs Forward-looking:**

- **Historical (RV, BV):** What happened? Based on realized price paths
- **Forward-looking (IV, VIX):** What does the market expect? Based on option prices

**Physical vs Risk-neutral:**

- **Physical $\mathbb{P}$ (RV, BV):** Real-world probabilities
- **Risk-neutral $\mathbb{Q}$ (IV, VIX):** Market-implied probabilities with risk premium

**Continuous vs Total:**

- **Continuous (BV):** Only diffusive component, robust to jumps
- **Total (RV):** Both diffusive and jump components

---

### 7.5 Why This Matters

1. **Risk Management:** Different measures for different purposes
   - VIX for hedging future volatility
   - RV for measuring realized risk exposure

2. **Volatility Trading:**
   - Variance swaps use RV as settlement
   - VIX futures/options use VIX index

3. **Model Calibration:**
   - Calibrate jump models using $RV - BV$
   - Calibrate diffusion models using BV

4. **Market Microstructure:**
   - Subsampling techniques essential for practical implementation
   - Balance between data frequency and noise

---

## 8. Mathematical Foundations Summary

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

This is why high-frequency sampling (large $n$) theoretically improves QV estimation, but microstructure noise limits this in practice.

---

### 8.3 Convergence Results

**RV convergence:**

$$RV_{t,t+\tau}^{(n)} \xrightarrow{p} QV_{t,t+\tau} \quad \text{as } n \to \infty$$

**BV convergence:**

$$BV_{t,t+\tau}^{(n)} \xrightarrow{p} \int_t^{t+\tau} V_s \, ds \quad \text{as } n \to \infty$$

where $\xrightarrow{p}$ denotes convergence in probability.

---

## 9. References and Further Reading

### Key Papers

1. **Barndorff-Nielsen and Shephard (2002):** "Econometric analysis of realized volatility and its use in estimating stochastic volatility models"
2. **Barndorff-Nielsen and Shephard (2003):** "Realized power variation and stochastic volatility"
3. **Barndorff-Nielsen and Shephard (2004):** "Power and bipower variation with stochastic volatility and jumps"
4. **Barndorff-Nielsen and Shephard (2006):** "Econometrics of testing for jumps in financial economics using bipower variation"
5. **Carr and Madan (2001):** "Towards a theory of volatility trading"
6. **Zhang, Mykland, and Aït-Sahalia (2005):** "A tale of two time scales: Determining integrated volatility with noisy high-frequency data"
7. **Amaya et al. (2021):** Referenced for Cox process modeling in finance
8. **Protter (1992):** "Stochastic Integration and Differential Equations" - theoretical foundations
9. **CBOE White Paper:** "Volatility Index® Methodology" - official VIX construction

---

**End of Lecture Notes**
