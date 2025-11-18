## 1. Core Definitions: Futures vs. Options

* **Futures Contract:** An **obligation** for both parties to trade an asset at a predetermined price ($F$) on a future
  date ($T$).
    * **Long Payoff:** $S_T - F$ (profit if price goes up)
    * **Short Payoff:** $F - S_T$ (profit if price goes down)

* **Option Contract:** The **right**, but not the obligation, to buy (call) or sell (put) an asset at a predetermined
  *strike price* ($K$) on the expiration date ($T$).
    * **European Call Payoff:** $(S_T - K)_+$
    * **European Put Payoff:** $(K - S_T)_+$

* **Moneyness:**
    * **In-the-Money (ITM):** Positive payoff if exercised now. (Call: $S_T > K$; Put: $K > S_T$)
    * **Out-of-the-Money (OTM):** Zero payoff if exercised now.

---

## 2. American vs. European Options

This is a classic comparison point. The key is **when you can exercise**.

* **European:** Can *only* be exercised at expiration ($T$).
* **American:** Can be exercised at *any time* up to and including expiration ($T$).

**Key Value Relationships:**

* **American Put:** $P^{\text{Amer}} \ge P^{\text{Euro}}$. It's *always* more (or equally) valuable because you can take
  the strike price ($K$) early and earn interest on it.
* **American Call (No Dividends):** $C^{\text{Amer}} = C^{\text{Euro}}$. It is *never* optimal to exercise early. You're
  better off selling the option itself (which includes time value) or waiting.
* **American Call (With Dividends):** $C^{\text{Amer}} \ge C^{\text{Euro}}$. It *may* be optimal to exercise early,
  specifically to capture a large upcoming dividend payment.

---

## 3. The "Two Worlds": $\mathbb{P}$ vs. $\mathbb{Q}$

This is the most important concept in the notes.

* **$\mathbb{P}$ (Real-World Measure):**
    * **Use Case:** Statistical estimation, forecasting, risk management, calculating historical volatility/drift.
    * **Drift:** Contains a **risk premium** ($\mu^P > r$). This is the *actual* expected return you'd forecast.
    * **Motto:** "What we think will *actually* happen."

* **$\mathbb{Q}$ (Risk-Neutral Measure):**
    * **Use Case:** **Pricing derivatives** (options, futures, swaps).
    * **Drift:** The expected return on all assets is the **risk-free rate** ($r$). There is *no* risk premium.
    * **Motto:** "A mathematical tool to get the *right price*."

* **The Workflow:**
    1. **Model in $\mathbb{P}$:** Use historical data to model returns (e.g., the SVJ model).
    2. **Transform to $\mathbb{Q}$:** Apply the **Radon-Nikodym derivative** to add in *risk premiums* ($\lambda$ for
       diffusion, $\gamma$ for jumps). This changes the model's drift.
    3. **Price in $\mathbb{Q}$:** Calculate the price as the discounted expected payoff under this new $\mathbb{Q}$
       measure.
  > $\text{Price}_t = \mathbb{E}^Q_t[\text{Discount Factor} \times \text{Payoff}_T]$

---

## 4. The Pricing Tools: MGF vs. CF

* **MGF (Moment Generating Function):** $M_X(\xi) = \mathbb{E}[e^{\xi X}]$
    * Generates **raw moments** (like $\mathbb{E}[X]$, $\mathbb{E}[X^2]$) through derivatives at zero.
    * **CRITICAL FLAW:** **May not exist** for heavy-tailed distributions (like Student's-t), which are common in
      finance.

* **CGF (Cumulant Generating Function):** $\psi_X(\xi) = \log(M_X(\xi))$
    * Generates **cumulants** (like Mean, Variance, Skewness) through derivatives.

* **CF (Characteristic Function):** $C_X(\xi) = \mathbb{E}[e^{i\xi X}]$
    * This is an MGF with a complex argument: $C_X(\xi) = M_X(i\xi)$.
    * **KEY ADVANTAGE:** It **ALWAYS exists** for all distributions. This is the robust tool used in modern pricing
      models.
    * **Gil-Pelaez Theorem:** A formula that uses the CF to *invert* back to the CDF (i.e., get probabilities from the
      CF).

---

## 5. The Model: SVJ and Log-Returns

* **Why Log-Returns ($R_t$)?**
    1. **Stationarity:** Log-returns are roughly stationary (stable mean/variance), while prices ($S_t$) are not.
    2. **Time-Additivity:** A multi-period return is the *sum* of single-period returns. $\log(S_T/S_0) = \sum R_t$.

* **SVJ (Stochastic Volatility with Jumps) Model:**
  > $R_{t+1} = \alpha^P + \sqrt{V_{t+1}} z_{t+1} + J_{t+1}$
* **Why is it better than Black-Scholes?**
    * **Stochastic Volatility ($V_{t+1}$):** Captures **volatility clustering** (high-vol periods are followed by
      high-vol periods).
    * **Jumps ($J_{t+1}$):** Captures **fat tails (kurtosis)** and **skewness** (crashes) seen in real markets.

* **The Convexity Correction (Crucial Formula):**
    * You *cannot* just exponentiate the log-drift (Jensen inequality):
      $\mathbb{E}[S_{t+1}] \neq S_t \cdot e^{\mathbb{E}[\text{log-return}]}$.
    * The expected simple return ($\mu^P$) is the log-drift ($\alpha^P$) **plus** a correction term for volatility and
      jumps.
    * Example (simple, no jumps): $\alpha^P = \mu^P - \frac{1}{2}V$

---

## 6. The Option Pricing Formula (The "Goal")

This is how all the pieces fit together.

1. The option price is always decomposed into a Black-Scholes-like structure:
   > $O_t = S_t \Pi_1 - P(t,T)K \Pi_2$
    * $P(t,T)$ is the discount factor (price of a zero-coupon bond).

2. $\Pi_1$ and $\Pi_2$ are probabilities calculated in the $\mathbb{Q}$ (risk-neutral) world:
    * **$\Pi_2$:** The risk-neutral probability of the option finishing **in-the-money**. (This is $N(d_2)$ in
      Black-Scholes).
    * **$\Pi_1$:** The risk-neutral probability of the option expiring in-the-money, but under a special measure known
      as the **Stock Numeraire Measure ($\tilde{\mathbb{Q}}$ or $\mathbb{Q}^S$)**. (This is $N(d_1)$ in Black-Scholes).

3. **The "Quiz" Trick:** We find these probabilities by inverting the **risk-neutral Characteristic Function (CF)**. The
   formulas are nearly identical:
    * To get $\Pi_2$, we use the CF evaluated at $(i\xi)$.
    * To get $\Pi_1$, we use the CF evaluated at $(i\xi + 1)$.
    * That `+1` shift is the only difference and is the key to the calculation.

* **Affine Models (e.g., Heston):** A "shortcut" class of models where the log-CF is a simple linear
  function ($A + B \cdot Y_t + C \cdot V_t$). This makes the integrals for $\Pi_1$ and $\Pi_2$ much faster to solve.

---

## 7. Hedging and Risk Management

* **Goal:** Create a *replicating portfolio* (of cash $\varphi_t$ and stock $\delta_t$) to offset the option's payoff.
* **Hedging Error:** The final mismatch between your option's obligation and your hedge's value.
  > $t^{\delta}_T = \text{Payoff} - V^{\delta}_T$ (You want this to be zero).
* **Transaction Costs:** A realistic hedge must account for the cost of trading: $\kappa S_t|\delta_{t+1} - \delta_t|$.
* **Optimal Hedging:** Find the delta ($\delta^*$) that minimizes a *risk measure* $\rho$ of the hedging error.

* **Key Risk Measures:**
    * **MSE (Mean Square Error):** $\mathbb{E}[(\text{error})^2]$. Simple, but penalizes gains and losses equally.
    * **SMSE (Semi Mean-Square Error):** $\mathbb{E}[(\text{error})^2 \text{ only if error is a loss}]$. More realistic;
      you *only* care about losses.
    * **CVaR (Conditional Value-at-Risk):** The *average loss* in the worst-case scenarios (e.g., in the worst 5% of
      outcomes). This focuses on **tail risk**.