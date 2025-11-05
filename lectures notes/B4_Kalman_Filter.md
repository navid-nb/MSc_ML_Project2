# Kalman Filter - Lecture Notes

**Author:** Genevieve Gauthier  
**Date:** May 28, 2025

---

## 1. Introduction

### 1.1 Overview

This lecture provides a detailed study of state-space models and their application to filtering problems, with specific focus on:

- Estimation of unobserved latent variables using observed signals
- Theoretical framework through multivariate random variables, expectations, and covariance structures
- The Kalman filter as a recursive algorithm for linear Gaussian models

---

### 1.2 Main Objectives

The fundamental concept of **filtering** addresses the problem of computing the filtered density of a latent variable given available observations.

**Key goals:**

1. Estimate unobserved latent variables $Z_1, Z_2, \ldots, Z_T$ using observed signal variables $Y_1, Y_2, \ldots, Y_T$
2. Derive Kalman filter equations (prediction and update steps)
3. Apply maximum likelihood estimation for model parameters
4. Demonstrate applications to financial modeling (Vasicek model)

---

### 1.3 Examples of Filtering Applications

The general filtering framework (not necessarily limited to Kalman filter) includes:

- **Stochastic volatility filtering:** Extract volatility from returns time series
- **Default probability filtering:** Estimate default probabilities from CDS premiums time series

---

## 2. Mathematical Preliminaries

### 2.1 Multivariate Random Variables

Let $X = (X_1, \ldots, X_k)^T$ be a random vector of size $k \times 1$.

**Expectation:**

$$\mathbb{E}[X] = (\mathbb{E}[X_1], \ldots, \mathbb{E}[X_k])^T$$

A column vector containing the expectation of each entry.

**Covariance matrix:**

The $(i, j)$ entry of $\text{Var}[X]$ is $\text{Cov}[X_i, X_j]$.

---

### 2.2 Linear Transformations

If $A$ is an $m \times k$ matrix of constants:

$$\mathbb{E}[AX] = A\mathbb{E}[X]$$

$$\text{Var}[AX] = A\,\text{Var}[X]\,A^T$$

---

### 2.3 Multivariate Gaussian Distribution

If $X$ is multivariate Gaussian with expectation $\mu_{k \times 1}$ and covariance matrix $\Sigma_{k \times k}$, the density function is:

$$f(x) = (2\pi)^{-k/2} (\det \Sigma)^{-1/2} \exp\left(-\frac{1}{2}(x - \mu)^T\Sigma^{-1}(x - \mu)\right)$$

---

## 3. What is Filtering?

### 3.1 The Filtering Problem

The filtering problem consists of estimating the **filtered density**:

$$f(Z_t \mid Y_{1:t})$$

This represents the probability function of the unobserved variable $Z_t$ based on current information $Y_{1:t} = \{Y_1, \ldots, Y_t\}$.

---

### 3.2 Point Estimate

A point estimate is obtained as:

$$\hat{Z}_t = \int Z_t f(Z_t \mid Y_{1:t}) \, dZ_t$$

This is the conditional expectation $\mathbb{E}[Z_t \mid Y_{1:t}]$.

---

### 3.3 Precision Measure

The precision of the estimate is given by the conditional covariance:

$$\int (Z_t - \hat{Z}_t)(Z_t - \hat{Z}_t)^T f(Z_t \mid Y_{1:t}) \, dZ_t$$

---

### 3.4 The Estimation Problem

The estimation problem consists of estimating parameters based on the likelihood function:

$$f(Y_{1:T}; \Theta)$$

where $\Theta$ is the parameter set.

**Parameter estimation:**

The parameter estimate maximizes the log-likelihood function:

$$\mathcal{L}(\Theta) = \log f(Y_{1:T}; \Theta)$$

---

## 4. State-Space Model Specification

### 4.1 State Equation (Transition Equation)

The state equation establishes the relation between unobserved variables:

$$\underbrace{Z_t}_{m \times 1} = \underbrace{\mu_t}_{m \times 1} + \underbrace{F_t}_{m \times m} \underbrace{Z_{t-1}}_{m \times 1} + \underbrace{G_t}_{m \times p} \underbrace{w_t}_{\sim N(0_{p \times 1}, Q_t)}$$

where $Q_t$ is $p \times p$.

**Key features:**

- This relation must be **linear** for the Kalman filter to apply
- Variables $Z_t, Z_{t-1}$ (latent states) **cannot be observed directly**

---

### 4.2 Measurement Equation (Observation Equation)

The measurement equation describes the link between observed variables and latent variables:

$$\underbrace{Y_t}_{r \times 1} = \underbrace{d_t}_{r \times 1} + \underbrace{H_t}_{r \times m} \underbrace{Z_t}_{m \times 1} + \underbrace{\varepsilon_t}_{\sim N(0_{r \times 1}, R_t)}$$

where $R_t$ is $r \times r$.

**Key features:**

- This relation must also be **linear** for the Kalman filter
- Variables $Y_t$ (observations) **are observed/available**

---

### 4.3 Model Assumptions

The following independence assumptions are required:

1. $Z_{t-1}$ and $w_t$ are independent
2. $w_t$ and $\varepsilon_t$ are independent
3. $\mu_t, F_t, G_t, Q_t, d_t, H_t$, and $R_t$ are matrices of (potentially time-varying) parameters (not random)

---

### 4.4 Dimensions

- $m$: dimension of latent state vector
- $r$: dimension of observation vector
- $p$: dimension of state noise

---

## 5. Prediction and Filtering

### 5.1 A Priori Prediction

The prediction of latent variable $Z_t$ given past observations:

$$Z_{t|t-1} = \mathbb{E}^P[Z_t \mid Y_{1:t-1}]$$

This is called the **predicted a priori state estimate**.

---

### 5.2 A Posteriori Estimate (Filtered Value)

Once current observation $Y_t$ is available, we update the prediction:

$$Z_{t|t} = \mathbb{E}^P[Z_t \mid Y_{1:t}]$$

This is the **a posteriori state estimate** or **filtered value**.

---

### 5.3 Observation Prediction

The prediction of $Y_t$ knowing past observations:

$$Y_{t|t-1} = \mathbb{E}^P[Y_t \mid Y_{1:t-1}]$$

---

### 5.4 Color Coding Convention

- **Green colors:** Quantities that can be computed from observed variables (given model parameters)
  - **Light green:** One-period-ahead prediction
  - **Dark green:** Updated prediction including current observations
- **Red:** Unobserved latent variables
- **Blue:** Observed variables

---

## 6. Prediction Covariance Matrices

### 6.1 A Priori State Covariance

The covariance matrix of the difference between latent state and its one-period prediction:

$$P_{t|t-1} = \mathbb{E}^P[(Z_t - Z_{t|t-1})(Z_t - Z_{t|t-1})^T] \quad (m \times m)$$

**Verification that this is a covariance matrix:**

$$\begin{align}
\mathbb{E}^P[(Z_t - Z_{t|t-1})] &= \mathbb{E}^P[Z_t] - \mathbb{E}^P[\mathbb{E}^P[Z_t \mid Y_{1:t-1}]] \\
&= \mathbb{E}^P[Z_t] - \mathbb{E}^P[Z_t] = 0
\end{align}$$

Therefore, $P_{t|t-1}$ is indeed the covariance matrix.

---

### 6.2 A Posteriori State Covariance

Similarly, the covariance of the updated estimate:

$$P_{t|t} = \mathbb{E}^P[(Z_t - Z_{t|t})(Z_t - Z_{t|t})^T] \quad (m \times m)$$

---

### 6.3 Observation Prediction Covariance

Let the forecast error be:

$$e_t = Y_t - Y_{t|t-1}$$

The covariance matrix of the forecast error:

$$V_t = \mathbb{E}^P[e_t e_t^T] \quad (r \times r)$$

This provides information about the precision of the forecast.

---

## 7. The Kalman Filter Algorithm

### 7.1 Overview

The Kalman filter is:

- A **recursive algorithm** that operates over time
- Produces estimates of latent variables assuming parameters are known
- **Computationally efficient** due to closed-form solutions (enabled by linearity)

**Reference:** Kalman (1960) for the original paper; Hamilton (1994) and Remillard (2013) for textbook treatments.

---

### 7.2 Initial Conditions

**Assumption:** The initial state is $Z_0 \sim N(Z_{0|0}, P_{0|0})$

To initiate the filter:

- Must choose $Z_{0|0}$ and $P_{0|0}$
- The Markovian nature means the filter tends to forget initial conditions over time
- **Common choice:** $Z_{0|0} = 0$ and $P_{0|0} = pI$ where $I$ is identity matrix and $p$ is large

---

### 7.3 Summary of Kalman Filter Equations

**Given:** Initial state $Z_0 \sim N(Z_{0|0}, P_{0|0})$

**Prediction step:**

$$Z_{t|t-1} = \mu_t + F_t Z_{t-1|t-1}$$

$$Y_{t|t-1} = d_t + H_t Z_{t|t-1}$$

$$e_t = Y_t - Y_{t|t-1}$$

$$P_{t|t-1} = F_t P_{t-1|t-1} F_t^T + G_t Q_t G_t^T$$

$$V_t = H_t P_{t|t-1} H_t^T + R_t$$

**Update step:**

$$K_t = P_{t|t-1} H_t^T V_t^{-1}$$

$$Z_{t|t} = Z_{t|t-1} + K_t e_t$$

$$P_{t|t} = (I - K_t H_t) P_{t|t-1}$$

Where $K_t$ is the **Kalman gain matrix**.

---

## 8. Derivation of Kalman Filter Equations

### 8.1 A Priori State Prediction

Starting from the state equation:

$$Z_t = \mu_t + F_t Z_{t-1} + G_t w_t$$

Taking conditional expectation:

$$\begin{align}
Z_{t|t-1} &= \mathbb{E}^P[Z_t \mid Y_{1:t-1}] \\
&= \mathbb{E}^P[\mu_t + F_t Z_{t-1} + G_t w_t \mid Y_{1:t-1}] \\
&= \mu_t + F_t \mathbb{E}^P[Z_{t-1} \mid Y_{1:t-1}] + G_t \underbrace{\mathbb{E}^P[w_t \mid Y_{1:t-1}]}_{= 0} \\
&= \mu_t + F_t Z_{t-1|t-1}
\end{align}$$

---

### 8.2 Observation Prediction

From the measurement equation:

$$Y_t = d_t + H_t Z_t + \varepsilon_t$$

Taking conditional expectation:

$$\begin{align}
Y_{t|t-1} &= \mathbb{E}^P[Y_t \mid Y_{1:t-1}] \\
&= \mathbb{E}^P[d_t + H_t Z_t + \varepsilon_t \mid Y_{1:t-1}] \\
&= d_t + H_t \mathbb{E}^P[Z_t \mid Y_{1:t-1}] + \mathbb{E}^P[\varepsilon_t \mid Y_{1:t-1}] \\
&= d_t + H_t Z_{t|t-1}
\end{align}$$

---

### 8.3 Forecast Error

Simply:

$$e_t = Y_t - Y_{t|t-1}$$

---

### 8.4 A Priori State Covariance Derivation

The prediction error is:

$$\begin{align}
Z_t - Z_{t|t-1} &= (\mu_t + F_t Z_{t-1} + G_t w_t) - (\mu_t + F_t Z_{t-1|t-1}) \\
&= F_t(Z_{t-1} - Z_{t-1|t-1}) + G_t w_t
\end{align}$$

where $w_t \sim N(0_{p \times 1}, Q_t)$.

Therefore:

$$\begin{align}
P_{t|t-1} &= \mathbb{E}^P[(Z_t - Z_{t|t-1})(Z_t - Z_{t|t-1})^T] \\
&= F_t \mathbb{E}^P[(Z_{t-1} - Z_{t-1|t-1})(Z_{t-1} - Z_{t-1|t-1})^T] F_t^T \\
&\quad + F_t \mathbb{E}^P[(Z_{t-1} - Z_{t-1|t-1})] \mathbb{E}^P[w_t^T] G_t^T \\
&\quad + G_t \mathbb{E}^P[w_t] \mathbb{E}^P[(Z_{t-1} - Z_{t-1|t-1})^T] F_t^T \\
&\quad + G_t \mathbb{E}^P[w_t w_t^T] G_t^T \\
&= F_t P_{t-1|t-1} F_t^T + G_t Q_t G_t^T
\end{align}$$

The cross terms vanish due to independence assumptions.

---

### 8.5 Observation Prediction Covariance Derivation

The forecast error is:

$$\begin{align}
e_t &= Y_t - Y_{t|t-1} \\
&= (d_t + H_t Z_t + \varepsilon_t) - (d_t + H_t Z_{t|t-1}) \\
&= H_t(Z_t - Z_{t|t-1}) + \varepsilon_t
\end{align}$$

where $\varepsilon_t \sim N(0_{r \times 1}, R_t)$.

Therefore:

$$\begin{align}
V_t &= \mathbb{E}^P[e_t e_t^T] \\
&= H_t \mathbb{E}^P[(Z_t - Z_{t|t-1})(Z_t - Z_{t|t-1})^T] H_t^T + \mathbb{E}^P[\varepsilon_t \varepsilon_t^T] \\
&\quad + H_t \mathbb{E}^P[(Z_t - Z_{t|t-1})\varepsilon_t^T] + \mathbb{E}^P[\varepsilon_t(Z_t - Z_{t|t-1})^T] H_t^T \\
&= H_t P_{t|t-1} H_t^T + R_t
\end{align}$$

Again, cross terms vanish due to independence.

---

## 9. The Kalman Gain and Update Equations

### 9.1 The Kalman Gain Matrix

The Kalman gain matrix is defined as:

$$K_t = P_{t|t-1} H_t^T V_t^{-1}$$

---

### 9.2 A Posteriori State Estimate

The a posteriori estimate is the a priori estimate plus a correction term:

$$Z_{t|t} = \mathbb{E}^P[Z_t \mid Y_{1:t}] = Z_{t|t-1} + K_t e_t$$

The correction term accounts for the difference $e_t = Y_t - Y_{t|t-1}$ between predicted and realized observations.

---

### 9.3 Derivation of Kalman Gain (Univariate Case)

We want to minimize the variance of $Z_{t|t}$. The a posteriori covariance matrix is:

$$\begin{align}
P_{t|t} &= \mathbb{E}[(Z_t - Z_{t|t})(Z_t - Z_{t|t})^T] \\
&= \mathbb{E}[(Z_t - Z_{t|t-1} - K_t e_t)(Z_t - Z_{t|t-1} - K_t e_t)^T]
\end{align}$$

Expanding:

$$\begin{align}
P_{t|t} &= \mathbb{E}[(Z_t - Z_{t|t-1})(Z_t - Z_{t|t-1})^T] + \mathbb{E}[(K_t e_t)(K_t e_t)^T] \\
&\quad - \mathbb{E}[(Z_t - Z_{t|t-1})(K_t e_t)^T] - \mathbb{E}[(K_t e_t)(Z_t - Z_{t|t-1})^T]
\end{align}$$

Using $e_t = H_t(Z_t - Z_{t|t-1}) + \varepsilon_t$:

$$P_{t|t} = P_{t|t-1} + K_t V_t K_t^T - P_{t|t-1} H_t^T K_t^T - K_t H_t P_{t|t-1}$$

In one dimension:

$$P_{t|t} = P_{t|t-1} + K_t^2 V_t - 2P_{t|t-1} H_t K_t$$

Taking the derivative with respect to $K_t$:

$$\frac{\partial P_{t|t}}{\partial K_t} = 2K_t V_t - 2P_{t|t-1} H_t$$

Setting to zero (first-order condition):

$$K_t = P_{t|t-1} H_t^T V_t^{-1}$$

This result generalizes to higher dimensions. The Kalman gain **minimizes the trace** of $P_{t|t}$.

---

### 9.4 A Posteriori Covariance Update

Because $P_{t|t-1}$ and $V_t^{-1}$ are symmetric matrices:

$$K_t^T = V_t^{-1} H_t P_{t|t-1}$$

Substituting back:

$$\begin{align}
P_{t|t} &= P_{t|t-1} + K_t V_t V_t^{-1} H_t P_{t|t-1} - P_{t|t-1} H_t^T K_t^T - K_t H_t P_{t|t-1} \\
&= P_{t|t-1} + K_t H_t P_{t|t-1} - P_{t|t-1} H_t^T K_t^T - K_t H_t P_{t|t-1} \\
&= P_{t|t-1} - P_{t|t-1} H_t^T K_t^T \\
&= P_{t|t-1}(I - H_t^T K_t^T)
\end{align}$$

Since $P_{t|t}$ is a symmetric covariance matrix:

$$P_{t|t} = (I - K_t H_t) P_{t|t-1}$$

---

## 10. Numerical Stability

### 10.1 The Problem

A covariance matrix should be positive definite. However, rounding errors in numerical implementation can violate this property, causing problems when computing the likelihood function.

---

### 10.2 Alternative Formulation

An alternative formulation enforces positive definiteness:

$$P_{t|t}^{-1} = P_{t|t-1}^{-1} + H_t^T R_t^{-1} H_t$$

$$Z_{t|t} = Z_{t|t-1} + P_{t|t} H_t^T R_t^{-1} e_t$$

$$K_t = P_{t|t} H_t^T R_t^{-1}$$

This formulation updates the inverse of the covariance matrix, which can be more numerically stable.

---

## 11. What Can a Kalman Filter Achieve?

### 11.1 Primary Goals

**Goal 1: Estimate latent variables $Z_t$ at each time point**

- Obtain a point estimate
- Measure its precision

**Goal 2: Compute log-likelihood function of observable variables $Y_{1:T}$**

- By optimizing the likelihood function, we can find parameter estimates

---

### 11.2 Conditional Distributions

If the initial state $Z_0 \sim N(Z_{0|0}, P_{0|0})$, then the following conditional laws are Gaussian:

$$Z_t \mid Y_{1:t-1} \sim N(Z_{t|t-1}, P_{t|t-1})$$

$$Z_t \mid Y_{1:t} \sim N(Z_{t|t}, P_{t|t})$$

$$Y_t \mid Y_{1:t-1} \sim N(Y_{t|t-1}, V_t)$$

---

### 11.3 Specific to the Kalman Filter

Because the model is **linear**, these conditional expectations and conditional covariances can be solved in **closed form**, making the filter very computationally efficient.

---

## 12. Parameter Estimation via Maximum Likelihood

### 12.1 Likelihood Function

The log-likelihood function is proportional to:

$$\mathcal{L}(\Theta) = -\sum_{t=1}^T \log(\det V_t) - \sum_{t=1}^T e_t^T V_t^{-1} e_t$$

where $\Theta$ represents the parameter set.

---

### 12.2 Maximum Likelihood Estimation

Parameters are obtained by maximizing the log-likelihood:

$$\hat{\Theta} = \arg\max_{\Theta} \mathcal{L}(\Theta)$$

**Process:**

1. For a given parameter vector $\Theta$, run the Kalman filter to compute $\{e_t\}$ and $\{V_t\}$
2. Evaluate the log-likelihood $\mathcal{L}(\Theta)$
3. Use numerical optimization to find $\Theta$ that maximizes $\mathcal{L}(\Theta)$

---

## 13. Application: Vasicek Model for Interest Rates

### 13.1 The Vasicek Model

The Vasicek (1977) model specifies that the instantaneous interest rate follows:

$$dr_t = \kappa(\theta - r_t)dt + \sigma dW_t$$

where:

- $\kappa$: mean reversion speed
- $\theta$: long-term mean
- $\sigma$: volatility
- $W$: Brownian motion

---

### 13.2 Strong Solution

The strong solution is:

$$r_{t+\Delta} = r_t e^{-\kappa\Delta} + \theta(1 - e^{-\kappa\Delta}) + \sigma e^{-\kappa(t+\Delta)} \int_t^{t+\Delta} e^{\kappa s} dW_s$$

---

### 13.3 Conditional Distribution

The conditional law of $r_{t+\Delta}$ given $r_t$ is Gaussian:

**Mean:**

$$\mathbb{E}[r_{t+\Delta} \mid r_t] = r_t e^{-\kappa\Delta} + \theta(1 - e^{-\kappa\Delta})$$

**Variance:**

$$\text{Var}[r_{t+\Delta} \mid r_t] = \frac{\sigma^2(1 - e^{-2\kappa\Delta})}{2\kappa}$$

---

### 13.4 Discrete-Time Version

$$r_{t+\Delta} = r_t e^{-\kappa\Delta} + \theta(1 - e^{-\kappa\Delta}) + \sigma\sqrt{\frac{1 - e^{-2\kappa\Delta}}{2\kappa}} \, w_t$$

where $w_t \sim N(0, 1)$.

---

### 13.5 State-Space Representation

Assuming daily time step ($\Delta = 1/252$):

**State equation:**

$$Z_t = \mu_t + F_t Z_{t-1} + G_t w_t$$

where:

- $Z_t = r_{t\Delta}$
- $\mu_t = \theta(1 - e^{-\kappa\Delta})$
- $F_t = e^{-\kappa\Delta}$
- $G_t = 1$
- $Q_t = \frac{\sigma^2(1 - e^{-2\kappa\Delta})}{2\kappa}$

---

## 14. Zero-Coupon Bond Pricing

### 14.1 Bond Price Formula

The time $t$ value of a zero-coupon bond paying $1 at time $T$ is:

$$P(t,T) = \exp(-A(t,T)r_t - B(t,T))$$

where:

$$A(t,T) = \frac{1 - e^{-\kappa(T-t)}}{\kappa}$$

$$B(t,T) = \left((T - t) - A(t,T)\right)\left(\theta - \frac{\lambda}{\kappa} - \frac{\sigma^2}{2\kappa^2}\right) + \frac{\sigma^2}{4\kappa}A^2(t,T)$$

and $\lambda$ is the price of risk.

---

### 14.2 Zero-Coupon Yield

Since $P(t,T) = e^{-y(t,T)(T-t)}$, we have:

$$y(t,T) = -\frac{\log P(t,T)}{T - t} = \frac{A(t,T)}{T - t}r_t + \frac{B(t,T)}{T - t}$$

This is **linear in $r_t$**, which is crucial for applying the Kalman filter.

---

### 14.3 Measurement Equation

For various maturities $T_1, \ldots, T_r$:

$$\begin{bmatrix} y(t,T_1) \\ \vdots \\ y(t,T_r) \end{bmatrix} = d_t + H_t r_t + \varepsilon_t = \begin{bmatrix} B(t,T_1)/(T_1-t) \\ \vdots \\ B(t,T_r)/(T_r-t) \end{bmatrix} + \begin{bmatrix} A(t,T_1)/(T_1-t) \\ \vdots \\ A(t,T_r)/(T_r-t) \end{bmatrix} r_t + \varepsilon_t$$

where:

$$R_t = \begin{bmatrix} \sigma_1^2 & & 0 \\ & \ddots & \\ 0 & & \sigma_r^2 \end{bmatrix}$$

---

### 14.4 Complete State-Space Model

**State equation:**

$$r_{t+\Delta} = \theta(1 - e^{-\kappa\Delta}) + e^{-\kappa\Delta} r_t + \sigma\sqrt{\frac{1 - e^{-2\kappa\Delta}}{2\kappa}} \, w_t$$

**Measurement equation:**

$$y(t,T_i) = \frac{B(t,T_i)}{T_i - t} + \frac{A(t,T_i)}{T_i - t} r_t + \varepsilon_t^i$$

This allows us to:

1. Filter the instantaneous rate $r_t$ from observed bond yields
2. Estimate model parameters $(\kappa, \theta, \sigma, \lambda, \{\sigma_i\})$ using MLE

---

## 15. Key Takeaways

### 15.1 State-Space Models

State-space models consist of:

- **State equation:** Evolution of hidden state
- **Measurement equation:** Link between observations and hidden state

---

### 15.2 The Kalman Filter

The Kalman filter provides:

- Optimal estimates of hidden states in linear Gaussian models
- Recursive updates as new observations arrive
- Closed-form solutions (computationally efficient)
- Likelihood evaluation for parameter estimation

---

### 15.3 Requirements

For Kalman filter applicability:

- **Linearity:** Both equations must be linear
- **Gaussian noise:** Error terms must be Gaussian
- **Known parameters:** Or estimate them via MLE

---

### 15.4 Algorithm Structure

Two-step recursion:

1. **Prediction step:** Project state and observations forward
2. **Update step:** Correct predictions using new observations

---

### 15.5 Applications

The framework applies to many domains:

- **Finance:** Interest rate models, volatility filtering
- **Engineering:** Navigation, control systems
- **Economics:** Unobserved components models
- **Signal processing:** Noise reduction, tracking

---

## 16. References

**Key References:**

1. **Kalman, R. E. (1960).** "A new approach to linear filtering and prediction problems." *Journal of Basic Engineering*, 82(1):35–45.
2. **Hamilton, J. D. (1994).** *Time Series Analysis*. Princeton University Press.
3. **Remillard, B. (2013).** *Statistical methods for financial engineering*. CRC Press.
4. **Vasicek, O. (1977).** "An equilibrium characterization of the term structure." *Journal of Financial Economics*, 5(2):177–188.

---

## 17. Summary of Notation

### 17.1 Dimensions

- $m$: dimension of state vector
- $r$: dimension of observation vector
- $p$: dimension of state noise
- $T$: total number of time periods

---

### 17.2 Variables

- $Z_t$: latent state ($m \times 1$)
- $Y_t$: observation ($r \times 1$)
- $w_t$: state noise $\sim N(0, Q_t)$
- $\varepsilon_t$: measurement noise $\sim N(0, R_t)$

---

### 17.3 Parameters

- $\mu_t, F_t, G_t$: state equation parameters
- $d_t, H_t$: measurement equation parameters
- $Q_t$: state noise covariance
- $R_t$: measurement noise covariance

---

### 17.4 Filter Quantities

- $Z_{t|t-1}$: predicted state
- $Z_{t|t}$: filtered (updated) state
- $P_{t|t-1}$: predicted state covariance
- $P_{t|t}$: filtered state covariance
- $e_t$: innovation (forecast error)
- $V_t$: innovation covariance
- $K_t$: Kalman gain

---

**End of Lecture Notes**
