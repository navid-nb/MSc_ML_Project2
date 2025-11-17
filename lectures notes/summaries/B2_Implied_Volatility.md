## 1. The Core Idea: Why Model the IV Surface?

Instead of the traditional approach (modeling the stock price and *hoping* to get option prices right), this method
models the **entire Implied Volatility (IV) surface** directly.

* **The Problem:** Banks hold complex, illiquid (OTC) derivatives. How do you price and hedge them consistently with the
  liquid, traded options?
* **The Solution:** Build a model that *perfectly* fits the prices of all liquid options (the "IV surface") first. Then,
  use this fitted surface to price the illiquid ones. This is a **relative pricing** framework.

---

## 2. Key Definitions

* **Implied Volatility (IV):** The single volatility number ($\sigma$) that, when plugged into the **Black-Scholes
  formula**, makes the formula's price equal the *observed market price*.
  > **Important:** This does **NOT** mean the Black-Scholes model is correct. The "volatility smile" (where different
  strikes have different IVs) *proves* it's wrong. We are just using the B-S formula as a "language" or a *tool* to
  translate prices into comparable IVs.

* **Moneyness (M):** We don't use the strike price $K$. We use a normalized, scaled log-moneyness that is comparable
  across all maturities ($\tau$):
  > $M = \frac{1}{\sqrt{\tau}}\log\left(\frac{F_{t,\tau}}{K}\right)$

---

## 3. The Static Model (The 5-Factor Formula)

This is a "snapshot" model that describes the entire IV surface at a *single point in time* using just five
parameters ($\beta_1$ to $\beta_5$).

The model is: $\sigma(M, \tau) = \text{function of } (\beta_1, \beta_2, \beta_3, \beta_4, \beta_5)$

These 5 factors are designed to capture the known shapes of the surface:

1. **$\beta_1$ (Level):** The overall, long-term at-the-money (ATM) volatility.
2. **$\beta_2$ (Term Slope):** The slope of the "term structure" (e.g., short-term vs. long-term vol).
3. **$\beta_3$ (Moneyness Slope):** The main "smirk" or skew (e.g., OTM puts having higher IV than OTM calls).
4. **$\beta_4$ (Smile Attenuation):** How the "smile" (curvature) flattens out for longer maturities.
5. **$\beta_5$ (Smirk):** Captures the asymmetry of the smile.

---

## 4. Static Model Estimation (The "OLS++" Method)

* **The Problem:** Using simple OLS regression to find the 5 $\beta$s is **unstable**. The parameters can jump around
  wildly from one day to the next.
* **The Solution:** Use **Bayesian-Regularized OLS** (or "OLS++").
* **How it Works:** We "anchor" the regression by adding *priors* (our beliefs) into the estimation. These priors are:
    1. **Today's liquid data:** The observed 1-month and 1-year ATM IVs.
    2. **Yesterday's parameters:** The stable $\beta$s we estimated yesterday.
* **The Result:** This gives us smooth, stable, and economically sensible $\beta$ parameters over time.

---

## 5. Payoffs of the Static Model

Once we have our fitted, smooth surface, we can do three crucial things:

1. **Price Illiquid Options:** For any non-standard option, we find its $(M, \tau)$, plug it into our 5-factor formula
   to get its $\sigma$, and then use that $\sigma$ in the Black-Scholes pricer.
2. **Extract Risk-Neutral Densities (RNDs):** The **Breeden-Litzenberger** formula states that the probability
   distribution is the *second derivative* of option prices ($\frac{\partial^2 C}{\partial K^2}$). Because our surface
   is perfectly smooth, we can take this derivative analytically to get a smooth, **arbitrage-free** probability
   distribution.
3. **Calculate "Smile-Consistent" Greeks:** We can calculate $\Delta$, $\Gamma$, and $\vartheta$ (Vega) from our smooth
   surface. These are *more accurate* than standard Black-Scholes Greeks because they fully respect the market's
   smile/smirk.

**Crucial Property:** The raw market data often has small (butterfly/calendar) arbitrage violations. The fitted surface
is smooth and **removes these arbitrages**, making it a reliable tool.

---

## 6. The Dynamic Model (JIVR)

The static model is a snapshot. The dynamic model is a *movie* that describes how the *entire surface moves* over time.

* **Name:** JIVR = **J**oint dynamics of **I**mplied **V**olatility and **R**eturns.
* **What it does:** It's a complex model (a VAR-NGARCH with NIG shocks and a copula) that jointly models two things
  evolving together:
    1. The S&P 500 log-return.
    2. All 5 of the IV surface factors ($\beta_1 \dots \beta_5$).
* **Key Correlations:** The model captures the "leverage effect":
    * **Returns vs. Level (-0.55):** Market goes down, vol level ($\beta_1$) spikes up.
    * **Returns vs. Term Slope (-0.69):** Market goes down, term slope ($\beta_2$) spikes (i.e., short-term vol spikes
      *much more* than long-term vol).

---

## 7. JIVR's "Secret Sauce": The Forward-Looking Anchor

This is the most important innovation of the dynamic model.

> The model forces the stock's historical variance process (its NGARCH model) to mean-revert **towards the 1-month ATM
implied volatility** taken directly from the option surface.

* **Why this matters:** This creates a direct, **forward-looking** link between the "real world" ($\mathbb{P}$) of stock
  returns and the "risk-neutral world" ($\mathbb{Q}$) of option prices. It uses the market's own forecast (the 1-month
  IV) to help predict the stock's *actual* future volatility.

---

## 8. Dynamic Model Applications (Forecasting)

Because the JIVR model can simulate the *joint* future paths of the stock *and* the entire IV surface, it can be used
for advanced risk management.

* **Portfolio P&L:** You can simulate thousands of scenarios to get a full Profit & Loss *distribution* for a complex
  option portfolio (like a straddle or strangle).
* **Reliable VaR/CVaR:** From that P&L distribution, you can calculate accurate **Value-at-Risk (VaR)** and *
  *Conditional VaR (CVaR)** that account for smile risk.
* **VIX Forecasting:** The JIVR model is *significantly better* at forecasting the VIX distribution than a model that
  just looks at the VIX index itself. This is because JIVR uses information from the *entire surface* to inform its VIX
  forecast.

---

## 9. Summary: Standard vs. IV Surface Approach

| Aspect               | Standard Approach             | IV Surface (JIVR) Approach                       |
|:---------------------|:------------------------------|:-------------------------------------------------|
| **Starting Point**   | Model stock returns           | Model the IV surface                             |
| **Option Prices**    | An *output* (often wrong)     | An *input* (fit by construction)                 |
| **Information Used** | Historical stock returns only | Historical returns **+** all option prices       |
| **Forward-Looking?** | No                            | **Yes (via the IV anchor)**                      |
| **Greeks**           | Model-dependent (flat vol)    | Smile-consistent (market-based)                  |
| **Primary Use**      | Price assets                  | Price/hedge derivatives *relative* to the market |
