# Particle Filter - Complete Lecture Notes

The Particle Filter is a powerful simulation-based algorithm used
to estimate hidden variables in non-linear and non-Gaussian systems.
Unlike the Kalman filter, it does not rely on linear algebra, but
rather on the "survival of the fittest" principle applied to
random samples.

## 1. Probability Theory Reminders

Before building the filter, we need to recall three key concepts
from probability theory: Bayes' rule, Expectation, and the
Multivariate Chain Rule.

### 1.1 Conditional Density & Bayes' Rule

The engine of filtering is **Bayes' Rule**. It allows us to flip
conditional probabilities. We observe $y$ and want to know the
probability of $x$.

$$f(x|y) = \frac{f(y|x)f(x)}{f(y)}$$

Where:

* $f(x|y)$: The **posterior** (what we want to know).
* $f(y|x)$: The **likelihood** (how likely is the data given the state).
* $f(x)$: The **prior** (what we thought before seeing data).
* $f(y)$: The **evidence** (normalization constant).

### 1.2 Expectation Operators

We often don't care about the density function itself, but rather
an estimate (like the mean) derived from it.

$$\mathbb{E}[g(X)] = \int g(x)f(x)dx$$

The particle filter approximates this integral by replacing it
with a sum over many random samples.

### 1.3 Multivariate Extensions (The Chain Rule)

For a time-series $x_{1:T} = \{x_1, \ldots, x_T\}$, the joint
density can be broken down into a sequence of conditional steps:

$$f(x_{1:T}) = f(x_1) \prod_{t=2}^T f(x_t|x_{1:t-1})$$

This structure (current state depends on past states) is the
foundation of time-series modeling.

---

## 2. State-Space Models and Filtering

### 2.1 State-Space Representation

We distinguish between two types of variables:

1. **Latent Variables ($u_t$):** The hidden "truth" we want to
   find (e.g., true volatility, true GPS location).
2. **Observable Variables ($o_t$):** The noisy data we actually
   see (e.g., daily returns, satellite signal).

**The State Equation (Dynamics):**
How the hidden state evolves from yesterday to today.
$$u_t = s(u_{t-1}, \eta_t)$$

**The Measurement Equation (Observation):**
How the hidden state translates into what we observe.
$$o_t = m(u_t, \varepsilon_t)$$

*Note: $\eta$ and $\varepsilon$ are noise terms. $s$ and $m$ are
functions (potentially non-linear).*

### 2.2 The Filtering Problem

**Objective:**
We want to find the **filtered density** $f(u_t|o_{1:t})$.
This is the probability distribution of the hidden state $u_t$
given all observations seen so far ($o_1 \dots o_t$).

Once we have this density, we can compute:

1. **Filtered Value:** The expected value (best guess) of the
   hidden state.
   $$\hat{u}_t = \mathbb{E}[u_t|o_{1:t}]$$

2. **Filtered Variance:** The uncertainty of our estimate.
   $$\hat{\sigma}_t^2 = \mathbb{E}[(u_t - \hat{u}_t)^2|o_{1:t}]$$

### 2.3 The Estimation Problem

We also want to find the model parameters $\Theta$ (e.g.,
mean reversion speed, volatility of volatility). We do this
by maximizing the **Likelihood Function**:

$$\hat{\Theta} = \arg\max \sum_{t=1}^T \log f(o_t|o_{1:t-1})$$

---

## 3. The Particle Filter Algorithm

### 3.1 Overview

The Kalman Filter solves this problem exactly, but *only* for
Linear, Gaussian systems.

The **Particle Filter** (or Sequential Monte Carlo) solves it for
*any* system by simulating thousands of possible paths.

* **Particles:** We generate $N$ random scenarios (particles).
* **Representation:** The cloud of particles represents the
  filtered density.
* **Mechanism:** Recursive Importance Sampling.

### 3.2 Step 1: Propagation (Propose)

We have $N$ particles representing the state yesterday ($u_{t-1}^{(i)}$).
We need to move them to today ($t$).

**Action:**
Simulate the next step for each particle using the model's
**State Equation** (transition density).

$$u_t^{(i)} \sim f(u_t | u_{t-1}^{(i)})$$

We now have a "cloud" of predictions for today's state. However,
these predictions ignore today's observation $o_t$. This is called
sampling from the **Proposal Density**.

### 3.3 Step 2: Importance Weighting (Correct)

Some particles will be "good" (consistent with the new observation $o_t$),
and some will be "bad" (inconsistent).

**Action:**
Assign a **weight** $\omega_t^{(i)}$ to each particle based on
how likely the observation $o_t$ is, given that particle's state.

$$\omega_t^{(i)} = \frac{f(o_t | u_t^{(i)})}{\sum_{j=1}^N f(o_t | u_t^{(j)})}$$

* **High weight:** The particle explains the observation well.
* **Low weight:** The particle explains the observation poorly.

This formula uses the **Measurement Equation** (observation density).

### 3.4 Step 3: Resampling (Survival of the Fittest)

Over time, a few particles will accumulate all the weight, while
most will have near-zero weight. This is called **Particle Degeneracy**.
We must fix this.

**Action:**
We randomly select $N$ new particles from our current set, *with
replacement*, using the weights as probabilities.

1. **Heavy particles** are selected multiple times (they have children).
2. **Light particles** are not selected (they die out).
3. **Reset:** After resampling, all new particles get equal weights ($1/N$).

**Result:**
The cloud of particles concentrates in the area of high probability.

### 3.5 Step 4: Log-Likelihood Computation

We can estimate the likelihood of the current observation $o_t$
by averaging the "un-normalized" weights of all particles before
resampling.

$$\mathcal{L}_{1:t} = \mathcal{L}_{1:t-1} + \log \left( \frac{1}{N} \sum_{i=1}^N f(o_t | u_t^{(i)}) \right)$$

---

## 4. Important Caveat: Non-Smooth Likelihood

### 4.1 The Problem

The resampling step (Step 3) is discrete. We either pick a
particle or we don't. This introduces **discontinuities** (jumps)
in the likelihood function.

If you try to optimize parameters $\Theta$ using Gradient Descent,
it will likely fail because the "surface" of the likelihood function
looks like a staircase, not a smooth hill.

### 4.2 The Solution: Continuous Resampling

To fix this, we use methods like **Malik & Pitt (2011)**.
Instead of discrete resampling, they construct a continuous
mapping. This smooths out the likelihood surface, allowing standard
gradient-based optimizers to work.

---

## 5. Application 1: Heston Stochastic Volatility

The Heston model is a classic test case for particle filters
because variance is a hidden state.

### 5.1 Model Structure

* **State ($V_t$):** The variance follows a mean-reverting
  square-root process (CIR process).
* **Observation ($S_t$):** The stock price evolves with
  stochastic volatility.

**Correlated Noise:**
A key difficulty in Heston is that price shocks and variance shocks
are correlated ($\rho \neq 0$). If the price drops, volatility usually
spikes.

### 5.2 Implementation Strategy

To use the particle filter, we discretize the continuous equations
(Euler-Maruyama).

1. **Propagate Variance:** Simulate $V_{t+1}^{(i)}$ given $V_t^{(i)}$.
2. **Measurement Density:** The log-return of the stock,
   conditional on the variance path, is Normally distributed.
   We use this Normal density to calculate the particle weights.

### 5.3 Extension: Using Realized Variance

We can dramatically improve the filter by adding more data.
Instead of just observing stock returns, we can also observe
**Realized Variance (RV)** (computed from 5-minute intraday returns).

**New Measurement Equation:**
$$RV_t \approx V_t + \text{Noise}$$

**Result:**
Because $RV_t$ is a direct (though noisy) measure of the hidden
state, the particle filter "locks on" to the true volatility much
faster. The confidence intervals become significantly narrower.

---

## 6. Application 2: GARCH with Jumps

This model assumes returns have a standard Gaussian component
plus a "Jump" component.

### 6.1 Model Structure

$$r_t = \mu + z_t + y_t$$

* $z_t$: Gaussian shock (normal volatility).
* $y_t$: Jump shock (rare, large events).

Both the Gaussian variance ($h_z$) and the Jump intensity ($h_y$)
follow GARCH-like processes.

### 6.2 The "Hidden" Challenge

Here, the **Jump ($y_t$)** is the latent variable. We see the
total return $r_t$, but we don't know if it came from a normal
move ($z_t$) or a jump ($y_t$).

### 6.3 Filtering Strategy

1. **Simulate Jumps:** For each particle, flip a coin (based on intensity)
   to decide if a jump occurred and how big it was.
2. **Deduce Gaussian:** If the total return is $5\%$ and the particle
   says the jump was $4\%$, the Gaussian part *must* be $1\%$.
3. **Weight:** Calculate the probability of that $1\%$ Gaussian
   move occurring. If it's highly unlikely (e.g., 10 standard deviations),
   that particle gets a low weight.

---

## 7. Calibration vs. Filtering

It is important to distinguish between these two approaches to
parameter estimation.

### 7.1 Calibration (Implied)

* **Data:** Option prices (Calls/Puts).
* **Method:** Minimize the error between Model Price and Market Price.
* **Nature:** "Snapshot" approach. Fits the model to *today's* market
  expectations. Ignores history.
* **Risk:** Can overfit if data is sparse.

### 7.2 Filtering (Historical)

* **Data:** Time-series of underlying returns (and optionally RV).
* **Method:** Maximize the Log-Likelihood of the historical sequence.
* **Nature:** "Movie" approach. Fits the model to the *dynamics*
  of the asset over time.
* **Benefit:** Provides a full historical trajectory of the hidden state.

---

## 8. Key Takeaways

### 8.1 When to use Particle Filters

Use them when the **Kalman Filter fails**:

1. **Non-Linearity:** The relationship between state and observation
   is curved/complex.
2. **Non-Gaussianity:** The shocks have fat tails, skewness, or jumps.

### 8.2 Best Practices

* **Particle Count:** Financial applications typically require
  $10,000$ to $50,000$ particles for stability.
* **Degeneracy:** Always monitor the "Effective Sample Size." If it
  drops too low, your particles have collapsed (one particle holds
  all the weight).
* **Resampling:** Essential to prevent degeneracy, but breaks
  differentiability. Use continuous resampling if optimizing parameters.
* **Data:** More data (e.g., Realized Variance, Options data)
  always helps the filter distinguish the signal from the noise.
