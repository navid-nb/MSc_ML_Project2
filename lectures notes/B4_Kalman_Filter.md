# Kalman Filter - Lecture Notes

## 1. Introduction

### 1.1 Overview

In many fields, from finance to engineering, we cannot observe
the variables we care about directly. We can only observe noisy
signals.

This lecture covers **State-Space Models** and the **Kalman Filter**.
The Kalman Filter is the standard tool for estimating these
unobserved ("latent") variables from observed signals, assuming
the system is linear and the noise is Gaussian.

### 1.2 Main Objectives

The fundamental goal of **filtering** is to compute the probability
density of the hidden variable given all the data we have seen so far.

**Key goals:**

1. **Estimate:** Find the hidden variables $Z_t$ using the
   observed signals $Y_t$.
2. **Algorithm:** Derive the Kalman filter recursive loop
   (Predict $\to$ Update).
3. **Calibration:** Use Maximum Likelihood Estimation (MLE) to
   find the model parameters.
4. **Application:** Apply this to the Vasicek interest rate model.

### 1.3 Examples of Filtering Applications

* **Stochastic Volatility:** We observe stock returns ($Y$), but
  we want to estimate the volatility ($Z$).
* **Default Probability:** We observe CDS premiums ($Y$), but
  we want to estimate the firm's probability of default ($Z$).
* **Navigation:** A GPS observes position ($Y$), but wants to
  estimate true velocity and location ($Z$).

---

## 2. Mathematical Preliminaries

To handle multiple variables evolving over time, we need
multivariate statistics.

### 2.1 Multivariate Random Variables

Let $X$ be a vector of size $k \times 1$.

* **Expectation:** $\mathbb{E}[X]$ is a column vector containing
  the mean of each entry.
* **Covariance matrix:** $\text{Var}[X]$ is a matrix where the
  $(i, j)$ entry is $\text{Cov}[X_i, X_j]$.

### 2.2 Linear Transformations

If we multiply a random vector $X$ by a matrix of constants $A$,
the statistics transform as follows:

$$\mathbb{E}[AX] = A\mathbb{E}[X]$$

$$\text{Var}[AX] = A\,\text{Var}[X]\,A^T$$

### 2.3 Multivariate Gaussian Distribution

The Kalman filter relies heavily on the Gaussian distribution.
If $X$ is Gaussian with mean $\mu$ and covariance $\Sigma$, its
density is fully defined by those two parameters.

Crucially, if a system is linear and starts with Gaussian noise,
**it stays Gaussian forever**. This is why the Kalman filter is computationally efficient—we only need to track the mean
and
variance.

---

## 3. What is Filtering?

### 3.1 The Filtering Problem

The problem is to find the **filtered density**:

$$f(Z_t \mid Y_{1:t})$$

This asks: "What is the distribution of the hidden state $Z_t$,
given the history of observations $Y_1, \ldots, Y_t$?"

### 3.2 Point Estimate and Precision

Since the density is Gaussian, we can summarize it with two numbers:

1. **Point Estimate ($\hat{Z}_t$):** The best guess for the state.
   This is the conditional expectation $\mathbb{E}[Z_t \mid Y_{1:t}]$.
2. **Precision:** How confident are we? This is the conditional
   covariance matrix.

### 3.3 The Parameter Estimation Problem

Before we can filter, we need the model parameters (matrices $F, H, Q, R$).
We find these by maximizing the **Likelihood Function**:

$$\mathcal{L}(\Theta) = \log f(Y_{1:T}; \Theta)$$

We tune the parameters $\Theta$ until the data we observed ($Y$)
becomes the most probable outcome.

---

## 4. State-Space Model Specification

A state-space model consists of two simultaneous equations.

### 4.1 State Equation (The Physics)

This describes how the hidden world evolves. It is a linear
regression of the state on its own past.

$$Z_t = \mu_t + F_t Z_{t-1} + G_t w_t$$

* $Z_t$: The hidden state (e.g., true temperature, true volatility).
* $F_t$: How the state evolves naturally (dynamics).
* $w_t$: The process noise (shocks to the system), $\sim N(0, Q_t)$.

### 4.2 Measurement Equation (The Sensor)

This describes how the hidden world generates our observations.

$$Y_t = d_t + H_t Z_t + \varepsilon_t$$

* $Y_t$: The observation (e.g., thermometer reading, stock return).
* $H_t$: The link between state and observation.
* $\varepsilon_t$: The measurement noise (sensor error), $\sim N(0, R_t)$.

### 4.3 Key Assumptions

For the standard Kalman filter to work:

1. **Linearity:** Both equations must be linear.
2. **Gaussianity:** The noises $w_t$ and $\varepsilon_t$ must be Gaussian.
3. **Independence:** The state noise and measurement noise are
   independent of each other.

---

## 5. Prediction and Filtering Concepts

The Kalman filter is a cycle of "Predict" then "Correct."

### 5.1 A Priori Prediction (Before seeing $Y_t$)

We predict where the state will be at time $t$ using only
data up to $t-1$.
$$Z_{t|t-1} = \mathbb{E}^P[Z_t \mid Y_{1:t-1}]$$

### 5.2 A Posteriori Estimate (After seeing $Y_t$)

We observe $Y_t$ and update our guess. This is the "Filtered Value."
$$Z_{t|t} = \mathbb{E}^P[Z_t \mid Y_{1:t}]$$

### 5.3 Color Coding Convention

To keep track of the math:

* **Green:** Quantities computed from observed data.
    * **Light Green:** One-step-ahead predictions.
    * **Dark Green:** Updated (filtered) estimates.
* **Red:** Unobserved latent variables ($Z$).
* **Blue:** Observed variables ($Y$).

---

## 6. Covariance Matrices (Tracking Uncertainty)

The filter tracks not just the state, but the *uncertainty*
of the state.

### 6.1 State Covariance ($P$)

This measures the error in our state estimate.

* **A Priori Uncertainty ($P_{t|t-1}$):** How uncertain are we
  before seeing the new data?
* **A Posteriori Uncertainty ($P_{t|t}$):** How uncertain are we
  after incorporating the new data?

### 6.2 Forecast Error Covariance ($V$)

We also predict the observation $Y$. The error is $e_t = Y_t - Y_{t|t-1}$.
The covariance of this error is $V_t$. This tells us how much
we *expect* the observation to deviate from our prediction.

---

## 7. The Kalman Filter Algorithm

The Kalman filter is a recursive loop. It assumes we have an
initial guess for the state $Z_0$.

### Step 1: The Prediction Step (Time Update)

We project the state and uncertainty forward in time using the
system dynamics ($F$).

**State Prediction:**
$$Z_{t|t-1} = \mu_t + F_t Z_{t-1|t-1}$$

**Uncertainty Prediction:**
$$P_{t|t-1} = F_t P_{t-1|t-1} F_t^T + \underbrace{G_t Q_t G_t^T}_{\text{Add Process Noise}}$$

**Observation Prediction:**
$$Y_{t|t-1} = d_t + H_t Z_{t|t-1}$$

**Forecast Metrics:**
$$e_t = Y_t - Y_{t|t-1} \quad \text{(Innovation)}$$
$$V_t = H_t P_{t|t-1} H_t^T + R_t \quad \text{(Innovation Variance)}$$

### Step 2: The Update Step (Measurement Update)

We compare our prediction to the actual observation $Y_t$ and
correct our estimate.

**Kalman Gain:**
$$K_t = P_{t|t-1} H_t^T V_t^{-1}$$

**State Update:**
$$Z_{t|t} = Z_{t|t-1} + K_t e_t$$

**Uncertainty Update:**
$$P_{t|t} = (I - K_t H_t) P_{t|t-1}$$

We then repeat this loop for $t+1$.

---

## 8. Understanding the Kalman Gain ($K_t$)

The Kalman Gain $K_t$ is the magic number that decides how much
we trust the new data versus our old model.

$$K_t \approx \frac{\text{State Uncertainty } (P)}{\text{Measurement Noise } (R)}$$

**Intuition:**

1. **High Measurement Noise ($R$ is large):** The sensor is bad.
   $K_t$ becomes small. The update $K_t e_t$ is small. We ignore
   the new data and stick to our prediction.
2. **High State Uncertainty ($P$ is large):** Our model is bad.
   $K_t$ becomes large. We trust the new data ($e_t$) heavily
   to correct our position.

**Derivation Note:**
Mathematically, the formula for $K_t$ is derived by minimizing
the trace of the posterior covariance matrix $P_{t|t}$. It is
the "optimal" weighting to minimize mean squared error.

---

## 9. Numerical Stability

In theory, covariance matrices ($P$) are always positive definite.
In practice, computers make rounding errors. If $P$ becomes
non-positive definite, the filter breaks.

**Alternative Formulation:**
To avoid this, we can sometimes update the *inverse* of the
covariance matrix (the Information Matrix). This is often
more numerically stable.

$$P_{t|t}^{-1} = P_{t|t-1}^{-1} + H_t^T R_t^{-1} H_t$$

---

## 10. Parameter Estimation (MLE)

Usually, we don't know the parameters $\Theta$ (like the mean reversion
speed or volatility). We use the Kalman filter to calculate the
Likelihood, and then an optimizer to maximize it.

**The Log-Likelihood Function:**

The Kalman filter gives us the forecast errors $e_t$ and their
variances $V_t$. Because the errors are Gaussian, the
log-likelihood is simply:

$$\mathcal{L}(\Theta) \propto -\frac{1}{2} \sum_{t=1}^T \left( \log(\det V_t) + e_t^T V_t^{-1} e_t \right)$$

**Procedure:**

1. Guess parameters $\Theta$.
2. Run the Kalman Filter loop.
3. Calculate $\mathcal{L}(\Theta)$.
4. Use a numerical optimizer to adjust $\Theta$ to maximize $\mathcal{L}$.

---

## 11. Application: Vasicek Model

Let's apply this to finance. The **Vasicek Model** describes
interest rates.

### 11.1 The Physics (SDE)

$$dr_t = \kappa(\theta - r_t)dt + \sigma dW_t$$
This is a continuous-time mean-reverting process.

### 11.2 State-Space Representation

We discretize this to fit our State Equation format ($Z_t = r_t$).

$$r_{t+\Delta} = \underbrace{\theta(1 - e^{-\kappa\Delta})}_{\mu} + \underbrace{e^{-\kappa\Delta}}_{F} r_t + \underbrace{\sigma\sqrt{\dots}}_{Q} w_t$$

This is a perfect linear regression of $r_{t+\Delta}$ on $r_t$.

### 11.3 The Observation (Bond Yields)

We cannot see the instantaneous rate $r_t$ directly. We see yields
on bonds with different maturities ($T_1, \dots, T_k$).

The Vasicek model gives a formula for yields that is **linear**
in $r_t$:
$$y(t, T) = A(T) + B(T)r_t$$

This fits our Measurement Equation format:
$$Y_t = d_t + H_t r_t + \varepsilon_t$$

**Conclusion:**
Since both the dynamics of $r_t$ and the pricing of yields are
linear, we can use the Kalman Filter to:

1. Extract the invisible spot rate $r_t$ from the yield curve.
2. Estimate the parameters $\kappa, \theta, \sigma$.

---

## 12. Key Takeaways

1. **Framework:** State-space models separate the hidden truth
   (State Equation) from the noisy data (Measurement Equation).
2. **Algorithm:** The Kalman Filter is an efficient, recursive
   algorithm for **Linear, Gaussian** systems.
3. **Mechanism:** It works by projecting uncertainty forward ($P_{t|t-1}$)
   and then crushing that uncertainty ($P_{t|t}$) using new
   data, weighted by the optimal Kalman Gain ($K_t$).
4. **Versatility:** It solves two problems at once: filtering
   the state and estimating the model parameters (via MLE).
