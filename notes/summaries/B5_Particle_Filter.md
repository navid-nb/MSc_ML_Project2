# Particle Filter

## 1. The Core Concept: Why use it?

* **The Limitation:** The **Kalman Filter** is mathematically elegant/exact, *but* it only works if the system is *
  *Linear** and **Gaussian**.
* **The Solution:** The **Particle Filter** (or Sequential Monte Carlo).
* **Capabilities:** It works for **Non-Linear** and **Non-Gaussian** systems (which is most of finance, e.g., stochastic
  volatility, jumps).
* **Mechanism:** Instead of tracking a mean and covariance matrix (math), it simulates thousands of random scenarios (
  particles) and uses a **"survival of the fittest"** evolutionary process to find the truth.

---

## 2. Mathematical Foundation: Bayes' Rule

The filter is built entirely on **Bayes' Rule**. We want to flip the probability to find the hidden state $x$ given the
data $y$.

$$f(x|y) = \frac{f(y|x)f(x)}{f(y)}$$

* **Posterior $f(x|y)$:** The goal. The probability of the state *after* seeing data.
* **Likelihood $f(y|x)$:** How well the state explains the data (Measurement Equation).
* **Prior $f(x)$:** Our guess *before* seeing the data (State Equation).

---

## 3. The Algorithm: The 3-Step Loop

You must memorize these three steps. The logic is: **Guess $\to$ Check $\to$ Evolve.**

### Step 1: Propagation (The "Blind" Guess)

* **Action:** Take all $N$ particles from yesterday ($u_{t-1}$) and simulate them forward one step using the **State
  Equation**.
* **Result:** A cloud of predictions for today ($u_t^{(i)}$).
* **Note:** This is done *blindly*, without looking at today's new market data ($o_t$). This draws from the **Proposal
  Density**.

### Step 2: Importance Weighting (The Check)

* **Action:** Compare each particle's prediction to the actual observed data ($o_t$).
* **Mechanism:** Assign a **weight** ($\omega^{(i)}$) to each particle.
    * Does the particle explain the data well? $\to$ **High Weight.**
    * Is the data impossible given this particle? $\to$ **Low Weight.**
* **Math:** Uses the **Measurement Density**.

### Step 3: Resampling (Survival of the Fittest)

* **The Problem:** **Degeneracy**. Over time, one particle will get 100% of the weight, and the other 9,999 will get 0.
  The filter collapses.
* **The Solution:** We randomly draw $N$ *new* particles from the old set, using the weights as probabilities.
    * **High-weight particles:** Are selected multiple times (they have "children").
    * **Low-weight particles:** Are not selected (they "die out").
* **Result:** The cloud naturally clusters around the truth.

---

## 4. The "Gotcha": Non-Smooth Likelihood

This is a specific technical problem regarding **Parameter Estimation**.

* **The Issue:** The **Resampling Step** (Step 3) is discrete (you pick a particle or you don't). This creates "jumps"
  or discontinuities in the Likelihood function.
* **The Consequence:** Standard optimizers (like Gradient Descent) fail because the surface isn't smooth—it looks like a
  staircase.
* **The Fix:** Use **Continuous Resampling** (e.g., Malik & Pitt). This smooths out the process so the optimizer can
  find the gradient.

---

## 5. Applications in Finance

### Heston Model (Stochastic Volatility)

* **Hidden State:** Variance ($V_t$).
* **Observation:** Stock Price ($S_t$).
* **The Trick:** You can drastically improve the filter by adding **Realized Variance (RV)** as a second observation.
  Since RV measures $V_t$ directly (albeit noisily), the particles "lock on" to the truth much faster.

### GARCH with Jumps

* **Hidden State:** The Jump ($y_t$).
* **The Challenge:** We see a return of -5%. Was it a normal high-volatility move, or a jump?
* **Filter Logic:** If a particle proposes a "normal" move of -5%, but the current volatility is low, that particle gets
  a tiny weight (it's highly unlikely). A particle proposing a "jump" gets a high weight.

---

## 6. Comparison: Calibration vs. Filtering

This is a classic "compare and contrast" topic.

| Feature         | **Calibration**                                          | **Filtering**                                                          |
|:----------------|:---------------------------------------------------------|:-----------------------------------------------------------------------|
| **Data Source** | Option Prices (Calls/Puts)                               | Historical Returns (Time Series)                                       |
| **Measure**     | $\mathbb{Q}$ (Risk-Neutral)                              | $\mathbb{P}$ (Real-World/Historical)                                   |
| **Perspective** | **Snapshot:** Fits the model to *today's* market prices. | **Movie:** Fits the model to the *dynamics* of the asset over history. |
| **Goal**        | Pricing derivatives consistent with the market.          | Finding hidden variables (volatility, jumps) in the past.              |

---

## 7. Summary Checklist

* **Kalman:** Linear + Gaussian.
* **Particle:** Non-Linear + Non-Gaussian.
* **Degeneracy:** The main risk (fix with Resampling).
* **Likelihood:** Calculated by summing the weights (before resampling).
* **Particle Count:** Usually need 10k–50k for stability.
