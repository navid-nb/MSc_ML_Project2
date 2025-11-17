## 1. The Building Block: Poisson vs. Cox Process

This is the tool for modeling *when* random events (like jumps) occur.

* **Poisson Process:** Counts events. It has a **constant** intensity, $\lambda$. (e.g., "events happen, on average, 3
  times per hour").
* **Cox Process (The Upgrade):** This is a Poisson process where the intensity, $\lambda_t$, is **itself a random
  process**.
    * **Why it matters:** This is far more realistic for finance. It allows for **jump clustering**—periods of high
      stress where many jumps are likely (high $\lambda_t$) and calm periods where few are (low $\lambda_t$).

---

## 2. The Theoretical "Ground Truth": Quadratic Variation (QV)

* **What it is:** The *theoretical* total variation of a price path, including both smooth moves and discrete jumps.
* **The Market Model:** We assume the log-price has two sources of risk:
  > $d\log(S_t) = (\text{Continuous Diffusion}) + (\text{Jump Process})$
* **The Most Important Decomposition:** The total Quadratic Variation (QV) is the *sum* of the variation from these two
  parts:
  > $QV_{T} = \underbrace{\int_0^T V_t \, dt}_{\text{Integrated Variance}} + \underbrace{\sum_{i=1}^{N_T} Y_i^2}_{\text{Sum of Squared Jumps}}$

This formula is the "ground truth" that we try to estimate.

---

## 3. The Practical Estimators: RV and BV

We can't see the theoretical $QV$, so we *estimate* it from high-frequency (intraday) data.

* **Realized Variance (RV):**
    * **Formula:** $RV = \sum R_{i}^2$ (the sum of squared intraday returns).
    * **What it Estimates:** It's a proxy for the *total* Quadratic Variation.
  > $RV \approx QV = (\text{Integrated Variance}) + (\text{Jumps})$

* **Bipower Variation (BV):**
    * **Formula:** $BV = \frac{\pi}{2} \sum |R_{i}| |R_{i-1}|$ (multiplies *adjacent* returns).
    * **What it Estimates:** It is **jump-robust**. By multiplying adjacent returns, the impact of a single large jump
      is minimized. It serves as a proxy for *only the continuous part*.
  > $BV \approx \text{Integrated Variance (the continuous part)}$

---

## 4. The "Money" Formula: Finding Jumps

By combining RV and BV, we can isolate the jump component. This is a guaranteed quiz topic.

* Since **RV** estimates (Continuous + Jumps)
* And **BV** estimates (Continuous only)
* ...The jump component is simply the difference:

> **$\text{Jump Variance} \approx \max(RV - BV, 0)$**

We use $\max(\dots, 0)$ because real-world data noise can sometimes make $BV > RV$.

---

## 5. The Real-World Problem: Microstructure Noise

* **The Problem:** Theory says "sample as fast as possible" ($n \to \infty$). But in practice, this is **wrong**.
* **Why?** At ultra-high frequencies, you stop measuring the true price and start measuring noise from:
    1. **Bid-Ask Bounce:** The price jumping between the bid and ask.
    2. **Price Discretization:** Prices rounding to the nearest cent.
* **The "Naive" Solution:** Just use 5-minute returns. This is bad because you *throw away* most of your data.
* **The "Correct" Solution: Subsampling**
    1. Create $k$ (e.g., 5) different 5-minute return grids, each starting at a different minute (1, 2, 3, 4, 5).
    2. Calculate the naive RV (or BV) on *each* of these $k$ grids.
    3. The final, robust estimate is the **average** of all $k$ estimators.

    * **Benefit:** This uses *all* available data while still being robust to microstructure noise.

---

## 6. The Forward-Looking View: IV and VIX

These measures are completely different. They are **forward-looking** and based on **option prices** (i.e., they are in
the risk-neutral $\mathbb{Q}$-world).

* **Implied Volatility (IV):**
    * **Definition:** The *one* volatility number ($\sigma$) you must plug into the **Black-Scholes formula** to make
      the formula's price equal the *observed market price*.
    * **Key Idea:** It's the market's *expectation* of volatility for a *single* strike and maturity.
    * **"Volatility Smile":** The fact that different strikes have different IVs is *proof* that the Black-Scholes model
      is wrong. IV is just a "language" for quoting prices.

* **The VIX Index ("Fear Index"):**
    * **Definition:** A *single* number representing the market's 30-day expected volatility.
    * **How it's Calculated:** It is a **model-free** calculation. It does *not* use Black-Scholes.
    * It is a specific weighted **sum of the prices of many out-of-the-money (OTM) puts and calls**.
    * **Formula:** $VIX^2 \approx \sum (\text{weight}) \times (\text{OTM Option Price})$

---

## 7. Volatility Quiz "Cheat Sheet"

| Measure                 | What It Is                        | $\mathbb{P}$ vs. $\mathbb{Q}$?  | Backward or Forward? | Captures Jumps?                    |
|:------------------------|:----------------------------------|:--------------------------------|:---------------------|:-----------------------------------|
| **$RV$** (Realized Var) | Sum of squared intraday returns   | **$\mathbb{P}$** (Historical)   | Backward             | **Yes** (Total Vol)                |
| **$BV$** (Bipower Var)  | Sum of adjacent absolute returns  | **$\mathbb{P}$** (Historical)   | Backward             | **No** (Continuous-only)           |
| **$IV$** (Implied Vol)  | Inverted from Black-Scholes       | **$\mathbb{Q}$** (Risk-Neutral) | Forward              | **Yes** (part of $\mathbb{Q}$-vol) |
| **$VIX$**               | Weighted sum of OTM option prices | **$\mathbb{Q}$** (Risk-Neutral) | Forward              | **No** (Assumes diffusion)         |
