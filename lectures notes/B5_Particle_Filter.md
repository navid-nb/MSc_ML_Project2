# Particle Filter - Comprehensive Lecture Notes

---

## 1. Probability Theory Reminders

### 1.1 Conditional Density Functions

If $X$ and $Y$ are two random variables, the conditional density function of $Y$ given $X = x$ is:

$$f(y|x) = \frac{f(x,y)}{f(x)}$$

where $f(x,y)$ is the joint density function and $f(x)$ is the marginal density function.

**Key relationships:**

$$f(x,y) = f(y|x)f(x)$$

**Bayes' rule:**

$$f(x|y) = \frac{f(x,y)}{f(y)} = \frac{f(y|x)f(x)}{f(y)}$$

**Marginal densities:**

$$f(x) = \int f(x,y)dy \quad \text{and} \quad f(y) = \int f(x,y)dx$$

---

### 1.2 Expectation Operators

$$\mathbb{E}[g(X)] = \int g(x)f(x)dx$$

In particular:

$$1 = \mathbb{E}[1] = \int f(x)dx$$

For multiple variables:

$$\mathbb{E}[g(X,Y)] = \int\int g(x,y)f(x,y)dy\,dx$$

---

### 1.3 Multivariate Extensions

If $x_{1:T} = x_1, \ldots, x_T$, then:

$$f(x_{1:T}) = f(x_T|x_{1:T-1})f(x_{1:T-1}) = \left(\prod_{t=2}^T f(x_t|x_{1:t-1})\right)f(x_1)$$

**Marginalization:**

$$f(x_{1:T}) = \int\cdots\int f(x_{1:T}, y_{1:T})dy_T\cdots dy_1$$

**Normalization:**

$$1 = \int\cdots\int f(x_{1:T})dx_T\cdots dx_1$$

---

## 2. State-Space Models and Filtering

### 2.1 State-Space Representation

**Goal:** Estimate latent (unobservable) variables $u_{1:T} = \{u_1, \ldots, u_T\}$ and parameters $\Theta$ from observable variables $o_{1:T} = \{o_1, \ldots, o_T\}$.

---

#### 2.1.1 State Equation

Describes the dynamics of state (latent, unobserved) variables:

$$u_t = s(o_{1:t-1}, u_{1:t-1}, \eta_t; \Theta)$$

where:
- $\eta_t$ is a noise term
- $s$ is a deterministic (potentially non-linear) function

---

#### 2.1.2 Measurement Equation

Links observable variables to state variables:

$$o_t = m(o_{1:t-1}, u_{1:t}, \varepsilon_t; \Theta)$$

where:
- $m$ is a deterministic (non-linear) function
- $\varepsilon_t$ is a noise term

---

### 2.2 Filtering Problem Formulation

The conditional density functions are:

- **Transition density:** $f(u_t|o_{1:t-1}, u_{1:t-1}; \Theta)$
- **Observation density:** $f(o_t|o_{1:t-1}, u_{1:t}; \Theta)$

These are generally known in closed-form and depend on parameter set $\Theta$.

**Notation simplification:** Drop explicit reference to $\Theta$:

$$f(u_t|o_{1:t-1}, u_{1:t-1}) = f(u_t|o_{1:t-1}, u_{1:t-1}; \Theta)$$

$$f(o_t|o_{1:t-1}, u_{1:t}) = f(o_t|o_{1:t-1}, u_{1:t}; \Theta)$$

---

### 2.3 The Filtering Problem

**Objective:** Estimate the filtered density $f(u_t|o_{1:t})$, which represents the probability distribution of the unobserved variable $u_t$ based on current information $o_{1:t}$.

---

#### 2.3.1 Filtered Value

$$\hat{u}_t = \mathbb{E}^P[u_t|o_{1:t}] = \int_D u_t f(u_t|o_{1:t})du_t$$

where $D = \mathbb{R}^d$ and $d$ is the dimension of $u_t$.

---

#### 2.3.2 Filtered Variance

$$\hat{\sigma}_t^2 = \mathbb{E}^P[(u_t - \hat{u}_t)^2|o_{1:t}] = \int_D (u_t - \hat{u}_t)^2 f(u_t|o_{1:t})du_t$$

The filtered density $f(u_t|o_{1:t})$ allows:

- Computation of confidence intervals
- Assessment of estimation precision

---

#### 2.3.3 General Expectation

$$\mathbb{E}[g(u_{1:t+1})|o_{1:t+1}] = \int_{D^{t+1}} g(u_{1:t+1})f(u_{1:t+1}|o_{1:t+1})du_{1:t+1}$$

---

### 2.4 The Estimation Problem

Estimate parameters $\Theta$ based on the likelihood function:

$$f(o_{1:T}) = \prod_{t=1}^T f(o_t|o_{1:t-1})$$

The parameter estimate maximizes the log-likelihood function:

$$\hat{\Theta} = \arg\max \sum_{t=1}^T \log f(o_t|o_{1:t-1})$$

---

## 3. Particle Filter Algorithm

### 3.1 Overview

The particle filter is a sequential Monte Carlo method that:

- Generates $n$ paths (particles) $\{u_{1:t}^{(i)}\}_{i=1}^n$
- These particles are distributed according to $f(u_{1:t}|o_{1:t})$
- Uses a recursion on time

**Key idea:** The model provides one-step ahead density functions, but we need the joint density function of all latent variables up to time $t$.

---

### 3.2 Step 1: Propagation

#### 3.2.1 Simulation from Proposal Density

**Action:** Simulate $u_{t+1}^{(i)}$ according to $f(u_{t+1}|o_{1:t}, u_{1:t}^{(i)})$ (the transition density from the model).

The path $u_{1:t+1}^{(i)}$ is simulated from the proposal density:

$$\varphi(u_{1:t+1}^{(i)}|o_{1:t}) = f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)})f(u_{1:t}^{(i)}|o_{1:t})$$

**Derivation:**

$$\varphi(u_{1:t+1}^{(i)}|o_{1:t}) = \frac{f(o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{1:t}, u_{1:t}^{(i)})} \cdot \frac{f(o_{1:t}, u_{1:t}^{(i)})}{f(o_{1:t})} = \frac{f(o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{1:t})} = f(u_{1:t+1}^{(i)}|o_{1:t})$$

This is the likelihood of the latent variable path up to time $t+1$ given observations up to time $t$.

**Visual representation:**

```
Path #1: u₁⁽¹⁾, ..., uₜ⁽¹⁾  →  uₜ₊₁⁽¹⁾
         ∼f(u₁:ₜ⁽¹⁾|o₁:ₜ)     f(uₜ₊₁⁽¹⁾|o₁:ₜ,u₁:ₜ⁽¹⁾)
         ──────────────────────────────────────
              ∼φ(u₁:ₜ₊₁⁽¹⁾|o₁:ₜ) = f(u₁:ₜ₊₁⁽¹⁾|o₁:ₜ) ≠ f(u₁:ₜ₊₁⁽¹⁾|o₁:ₜ₊₁)
...
Path #n: u₁⁽ⁿ⁾, ..., uₜ⁽ⁿ⁾  →  uₜ₊₁⁽ⁿ⁾
```

**Problem:** We simulated from $f(u_{1:t+1}|o_{1:t})$ but we need $f(u_{1:t+1}|o_{1:t+1})$!

---

#### 3.2.2 Computing Observation Density

**Action:** Compute $f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})$ from the measurement equation.

This is the likelihood of the next observation, conditionally on the simulated path $u_{1:t+1}^{(i)}$.

---

### 3.3 Step 2: Importance Weighting

#### 3.3.1 Connection to Target Density

We need to connect $f(u_{1:t+1}|o_{1:t+1})$ (target) with the simulation from $\varphi(u_{1:t+1}^{(i)}|o_{1:t})$ (proposal).

$$\mathbb{E}[g(u_{1:t+1})|o_{1:t+1}] = \int_{D^{t+1}} g(u_{1:t+1})f(u_{1:t+1}|o_{1:t+1})du_{1:t+1}$$

**Key transformation:**

$$= \int_{D^{t+1}} g(u_{1:t+1})\frac{f(o_{1:t+1}, u_{1:t+1})}{f(o_{1:t+1})}du_{1:t+1}$$

$$= \int_{D^{t+1}} g(u_{1:t+1})\frac{f(o_{t+1}|o_{1:t}, u_{1:t+1})}{f(o_{t+1}|o_{1:t})}f(u_{t+1}|o_{1:t}, u_{1:t})f(u_{1:t}|o_{1:t})du_{1:t+1}$$

$$= \int_{D^{t+1}} g(u_{1:t+1})\frac{f(o_{t+1}|o_{1:t}, u_{1:t+1})}{f(o_{t+1}|o_{1:t})}\varphi(u_{1:t+1}|o_{1:t})du_{1:t+1}$$

**Monte Carlo approximation:**

$$\approx \frac{1}{n}\sum_{i=1}^n g(u_{1:t+1}^{(i)})\frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{t+1}|o_{1:t})}$$

**Problem:** We don't know how to compute $f(o_{t+1}|o_{1:t})$ (the denominator)!

---

#### 3.3.2 Normalization Trick

Consider the special case $g(u_{1:t+1}) = 1$:

$$1 = \int_{\mathbb{R}^{t+1}} f(u_{1:t+1}|o_{1:t+1})du_{1:t+1}$$

$$= \int_{\mathbb{R}^{t+1}} \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1})}{f(o_{t+1}|o_{1:t})}\varphi(u_{1:t+1}|o_{1:t})du_{1:t+1}$$

$$\approx \frac{1}{n}\sum_{i=1}^n \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{t+1}|o_{1:t})}$$

By the strong law of large numbers:

$$\lim_{n\to\infty} \frac{1}{n}\sum_{i=1}^n \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{t+1}|o_{1:t})} = 1 \quad \text{almost surely}$$

---

#### 3.3.3 Importance Weights

Dividing by the normalization constant:

$$\mathbb{E}[g(u_{1:t+1})|o_{1:t+1}] \approx \frac{\frac{1}{n}\sum_{i=1}^n g(u_{1:t+1}^{(i)})\frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{f(o_{t+1}|o_{1:t})}}{\frac{1}{n}\sum_{j=1}^n \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(j)})}{f(o_{t+1}|o_{1:t})}}$$

$$= \sum_{i=1}^n g(u_{1:t+1}^{(i)})\omega_{1:t+1}^{(i)}$$

where the **importance weights** are:

$$\omega_{1:t+1}^{(i)} = \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{\sum_{j=1}^n f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(j)})}$$

**Visual representation:**

```
Path #1: u₁⁽¹⁾, ..., uₜ⁽¹⁾  →  uₜ₊₁⁽¹⁾      ω₁:ₜ₊₁⁽¹⁾g(u₁:ₜ₊₁⁽¹⁾)
                                f(uₜ₊₁⁽¹⁾|o₁:ₜ,u₁:ₜ⁽¹⁾)
         ──────────────────────────────────────────────────
              ∼f(u₁:ₜ₊₁⁽¹⁾|o₁:ₜ₊₁)
...
Path #n: similar structure
```

---

### 3.4 Step 3: Resampling

#### 3.4.1 Why Resampling is Needed

Given new observation $o_{t+1}$, some particles $u_{1:t+1}^{(i)}$ may be very unlikely (have very small weights).

**Problem:** Over time, only a few particles will have non-negligible weights (**particle degeneracy**).

**Solution:** Resample particles to focus computational effort on likely regions.

---

#### 3.4.2 Resampling Weights Derivation

Let:

$$w_{1:t}^{(i)} = \frac{f(u_{1:t}^{(i)}|o_{1:t})}{\sum_{j=1}^n f(u_{1:t}^{(j)}|o_{1:t})}$$

Assume previous resampling made $w_{1:t}^{(i)} = \frac{1}{n}$.

Therefore:

$$f(u_{1:t}^{(i)}|o_{1:t}) = w_{1:t}^{(i)}\sum_{j=1}^n f(u_{1:t}^{(j)}|o_{1:t}) = \frac{1}{n}\sum_{j=1}^n f(u_{1:t}^{(j)}|o_{1:t})$$

Since:

$$f(u_{1:t+1}^{(i)}|o_{1:t+1}) = \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)})}{f(o_{t+1}|o_{1:t})}f(u_{1:t}^{(i)}|o_{1:t})$$

$$= \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)})}{f(o_{t+1}|o_{1:t})}\frac{1}{n}\sum_{k=1}^n f(u_{1:t}^{(k)}|o_{1:t})$$

The **resampling weights** are:

$$w_{1:t+1}^{(i)} = \frac{f(u_{1:t+1}^{(i)}|o_{1:t+1})}{\sum_{j=1}^n f(u_{1:t+1}^{(j)}|o_{1:t+1})}$$

$$= \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)})}{\sum_{j=1}^n f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(j)})f(u_{t+1}^{(j)}|o_{1:t}, u_{1:t}^{(j)})}$$

---

#### 3.4.3 Resampling Procedure

1. Compute resampling weights $\{w_{1:t+1}^{(i)}\}_{i=1}^n$
2. Resample particles based on these weights to obtain indices $k_1, \ldots, k_n$
3. Rename: $u_{1:t+1}^{(i)} \leftarrow u_{1:t+1}^{(k_i)}$

**Result:** After resampling, particles $\{u_{1:t+1}^{(i)}\}_{i=1}^n$ are **independent and identically distributed** with density $f(u_{1:t+1}|o_{1:t+1})$.

---

### 3.5 Step 4: Log-Likelihood Computation

The log-likelihood can be computed recursively:

$$\mathcal{L}_{1:t+1}(\Theta) = \log f(o_{t+1}|o_{1:t}) + \mathcal{L}_{1:t}(\Theta)$$

$$= \log \int_{D^{t+1}} f(o_{t+1}, u_{1:t+1}|o_{1:t})du_{1:t+1} + \mathcal{L}_{1:t}$$

$$= \log \int_{D^{t+1}} f(o_{t+1}|o_{1:t}, u_{1:t+1})f(u_{t+1}|o_{1:t}, u_{1:t})f(u_{1:t}|o_{1:t})du_{1:t} + \mathcal{L}_{1:t}$$

$$\approx \log \frac{1}{n}\sum_{i=1}^n f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)}) + \mathcal{L}_{1:t}$$

$$= \log \frac{1}{n}\sum_{i=1}^n \delta_{1:t+1}^{(i)} + \mathcal{L}_{1:t}$$

---

## 4. Important Caveat: Non-Smooth Likelihood

### 4.1 The Problem

The resampling step makes the log-likelihood function $\mathcal{L}_{1:T}(\Theta)$ **non-smooth (discontinuous)**.

This creates severe challenges for:

- Gradient-based optimization algorithms
- Numerical maximization procedures

---

### 4.2 Example: Autoregressive Model

Consider a simple model solvable with Kalman filter:

$$u_t = \beta u_{t-1} + \eta_t$$

$$o_t = \alpha u_t + \varepsilon_t$$

When using particle filter with standard resampling, the log-likelihood as a function of $\alpha$ exhibits:

- Multiple discontinuities
- Jagged appearance
- Local optima

**Impact:** Gradient-based optimizers would fail to converge.

---

### 4.3 Solution: Continuous Resampling (Malik & Pitt, 2011)

For unidimensional weight functions, continuous resampling methods can:

- Smooth the likelihood function
- Enable gradient-based optimization
- Maintain consistency of estimates

The method modifies the resampling step to introduce continuity while preserving the asymptotic properties of the filter.

---

## 5. Application 1: Heston (1993) Stochastic Volatility Model

### 5.1 Model Specification

Under the physical measure $\mathbb{P}$:

**Asset price process:**

$$dS_t = \mu S_t dt + \sqrt{V_t}S_t dW_{S,t}$$

**Instantaneous variance process:**

$$dV_t = \kappa(\theta - V_t)dt + \sigma\sqrt{V_t}dW_{V,t}$$

where:

- $\langle W_S, W_V \rangle_t = \rho t$ (correlation)
- $q$: instantaneous dividend yield
- $\kappa$: speed of mean reversion
- $\theta$: long-run variance level
- $\sigma$: volatility of variance ("vol of vol")
- $\eta$: equity risk premium parameter

---

### 5.2 Decomposition of Brownian Motions

Let:

$$W_{S,t} = \rho W_{V,t} + \sqrt{1-\rho^2}W_{\perp,t}$$

where $W_{\perp}$ is a Brownian motion independent of $W_V$.

Itô's lemma implies:

$$d\log S_t = \frac{1}{S_t}dS_t - \frac{1}{2}\frac{1}{S_t^2}d\langle S \rangle_t = \left(\mu - \frac{1}{2}V_t\right)dt + \sqrt{V_t}dW_{S,t}$$

---

### 5.3 Discrete-Time Approximation

#### 5.3.1 State Equation (Euler-Maruyama Discretization)

In integral form:

$$V_{t\Delta} = V_{(t-1)\Delta} + \int_{(t-1)\Delta}^{t\Delta} \kappa(\theta - V_u)du + \sigma\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{V,u}$$

**Approximation:**

$$V_{t\Delta} \approx V_{(t-1)\Delta} + \kappa(\theta - V_{(t-1)\Delta})\Delta + \sigma\sqrt{V_{(t-1)\Delta}}\sqrt{\Delta}\varepsilon_{V,t}$$

Let $v_t = V_{t\Delta}$:

$$v_{t+1} = v_t + \kappa(\theta - v_t)\Delta + \sigma\sqrt{v_t}\sqrt{\Delta}\eta_{t+1}$$

where $\eta_{t+1} \sim N(0,1)$.

**Note:**

$$\varepsilon_{V,t} \approx \frac{v_{t+1} - v_t - \kappa(\theta - v_t)\Delta}{\sigma\sqrt{v_t}\sqrt{\Delta}}$$

and:

$$\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{V,u} \approx \sqrt{v_t}\sqrt{\Delta}\varepsilon_{V,t}$$

---

#### 5.3.2 Measurement Equation

**Log-return:**

$$\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}} = \mu\Delta - \frac{1}{2}\int_{(t-1)\Delta}^{t\Delta}V_u du + \int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{S,u}$$

**Approximation of integrated variance:**

$$\int_{(t-1)\Delta}^{t\Delta}V_u du \approx \frac{1}{2}(v_t + v_{t+1})\Delta = s_t^2$$

**Decompose the stochastic integral:**

$$\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{S,u} = \rho\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{V,u} + \sqrt{1-\rho^2}\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{\perp,u}$$

$$\approx \rho\sqrt{v_t}\sqrt{\Delta}\varepsilon_{V,t} + \sqrt{1-\rho^2}\sqrt{\frac{v_t + v_{t+1}}{2}}\sqrt{\Delta}\varepsilon_{\perp,t}$$

**Conditional distribution:**

$$\int_{(t-1)\Delta}^{t\Delta}\sqrt{V_u}dW_{\perp,u}\,\Big|\,\{V_u\}_{(t-1)\Delta \leq u \leq t\Delta} \sim N\left(0, \int_{(t-1)\Delta}^{t\Delta}V_u du\right)$$

**Final measurement equation:**

$$y_{t+1} = \log\frac{S_{(t+1)\Delta}}{S_{t\Delta}} \approx \mu\Delta - \frac{1}{2}\frac{v_t + v_{t+1}}{2}\Delta + \sqrt{\frac{v_t + v_{t+1}}{2}}\sqrt{\Delta}\varepsilon_{t+1}$$

where $\varepsilon_{t+1} \sim N(0,1)$.

Equivalently:

$$y_{t+1} \approx \mu\Delta - \frac{1}{2}s_t^2 + s_t\rho\varepsilon_{V,t} + s_t\sqrt{1-\rho^2}\varepsilon_{\perp,t}$$

where $s_t = \sqrt{\frac{v_t + v_{t+1}}{2}\Delta}$.

---

### 5.4 Transition and Observation Densities

#### 5.4.1 Transition Density

$$f(v_{t+1}|v_t) = \frac{1}{\sqrt{2\pi}\sigma\sqrt{v_t}\sqrt{\Delta}}\exp\left(-\frac{1}{2}\left(\frac{v_{t+1} - (v_t + \kappa(\theta - v_t)\Delta)}{\sigma\sqrt{v_t}\sqrt{\Delta}}\right)^2\right)$$

$$\approx \frac{1}{\sqrt{2\pi}}\exp\left(-\frac{1}{2}\varepsilon_{V,t}^2\right)$$

---

#### 5.4.2 Observation Density

Let:

$$m_t = \mu\Delta - \frac{1}{2}s_t^2 + s_t\rho\varepsilon_{V,t}$$

Then:

$$f\left(\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}}\,\Big|\,v_{(t-1)\Delta}, v_{t\Delta}\right) = \frac{1}{\sqrt{2\pi}}\frac{1}{s_t\sqrt{1-\rho^2}}\exp\left(-\frac{1}{2}\left(\frac{\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}} - m_t}{s_t\sqrt{1-\rho^2}}\right)^2\right)$$

---

### 5.5 Particle Filter Implementation

**Step 1: Propagation**

For $i \in \{1, 2, \ldots, N\}$, simulate:

$$V_{t\Delta}^{(i)} = V_{(t-1)\Delta}^{(i)} + \kappa(\theta - V_{(t-1)\Delta}^{(i)})\Delta + \sigma\sqrt{V_{(t-1)\Delta}^{(i)}}\sqrt{\Delta}\varepsilon_{V,t}^{(i)}$$

where $\varepsilon_{V,t}^{(i)} \sim N(0,1)$.

Note:

$$\varepsilon_{V,t}^{(i)} = \frac{V_{t\Delta}^{(i)} - V_{(t-1)\Delta}^{(i)} - \kappa(\theta - V_{(t-1)\Delta}^{(i)})\Delta}{\sigma\sqrt{V_{(t-1)\Delta}^{(i)}}\sqrt{\Delta}}$$

**Step 2: Compute Quantities**

$$s_t^{(i)} = \sqrt{\frac{1}{2}(V_{(t-1)\Delta}^{(i)} + V_{t\Delta}^{(i)})\Delta}$$

$$m_t^{(i)} \approx \mu\Delta - \frac{1}{2}(s_t^{(i)})^2 + s_t^{(i)}\rho\varepsilon_{V,t}^{(i)}$$

$$f\left(\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}}\,\Big|\,V_{(t-1)\Delta}^{(i)}, V_{t\Delta}^{(i)}\right) = \frac{1}{\sqrt{2\pi}s_t^{(i)}\sqrt{1-\rho^2}}\exp\left(-\frac{1}{2}\left(\frac{\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}} - m_t^{(i)}}{s_t^{(i)}\sqrt{1-\rho^2}}\right)^2\right)$$

**Step 3: Update Importance Weights**

$$\tilde{\omega}_t^{(i)} = f\left(\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}}\,\Big|\,V_{(t-1)\Delta}^{(i)}, V_{t\Delta}^{(i)}\right)$$

$$\omega_t^{(i)} = \frac{\tilde{\omega}_t^{(i)}}{\sum_{j=1}^N \tilde{\omega}_t^{(j)}}$$

**Step 4: Filtered Variance**

$$\hat{V}_{t\Delta} = \sum_{j=1}^N \omega_t^{(i)} V_{t\Delta}^{(i)}$$

**Step 5: Resampling**

Compute resampling weights:

$$\tilde{w}_t^{(i)} = f\left(\log\frac{S_{t\Delta}}{S_{(t-1)\Delta}}\,\Big|\,V_{(t-1)\Delta}^{(i)}, V_{t\Delta}^{(i)}\right) \times \frac{1}{\sqrt{2\pi}}\exp\left(-\frac{1}{2}(\varepsilon_{V,t}^{(i)})^2\right)$$

$$w_t^{(i)} = \frac{\tilde{w}_t^{(i)}}{\sum_{j=1}^N \tilde{w}_t^{(j)}}$$

Resample particles using multinomial resampling based on $\{w_t^{(i)}\}_{i=1}^N$.

---

### 5.6 Extension: Adding Realized Variance

Can include realized variance as additional observable:

$$RV_{(t-1)\Delta, t\Delta} = \int_{(t-1)\Delta}^{t\Delta}V_u du + \sigma_{RV}\varepsilon_{RV,t}$$

$$\approx \frac{1}{2}(v_t + v_{t+1})\Delta + \sigma_{RV}\varepsilon_{RV,t} = s_t^2 + \sigma_{RV}\varepsilon_{RV,t}$$

**Observation density:**

$$f(RV_{(t-1)\Delta,t\Delta}|V_{(t-1)\Delta}^{(i)}, V_{t\Delta}^{(i)}) = \frac{1}{\sqrt{2\pi}\sigma_{RV}}\exp\left(-\frac{1}{2}\left(\frac{RV_{(t-1)\Delta,t\Delta} - s_t^2}{\sigma_{RV}}\right)^2\right)$$

**Benefits:**

- Significantly improves filtering accuracy
- Reduces uncertainty in variance estimates
- Provides more stable parameter estimates

---

### 5.7 Simulation Results

**Setup:** 5 years of daily returns (simulated), 25,000 particles, $\Delta = 1/252$.

**Results with returns only:**

- Filtered variance tracks true variance but with significant uncertainty
- Confidence bands are wide
- Parameter estimates have moderate precision

**Results with returns and realized variance:**

- Filtered variance tracks true variance much more closely
- Confidence bands are significantly narrower
- Parameter estimates have higher precision
- Jumps in variance are captured more accurately

---

## 6. Application 2: GARCH with Jumps (Bégin et al. 2020)

### 6.1 Model Specification

#### 6.1.1 Return Decomposition

$$r_{t+1} = \mu_{t+1} - \xi_{t+1} + z_{t+1} + y_{t+1}$$

where:

**Predictable component (risk-neutral drift + risk premium):**

$$\mu_{t+1} = r_{f,t+1} + \lambda_M h_{z,t+1} + \gamma_M h_{y,t+1}$$

**Convexity correction:**

$$\xi_{t+1} = \xi_{z,t+1}(1) + \xi_{y,t+1}(1) = \frac{1}{2}h_{z,t+1} + \Pi_M(1)h_{y,t+1}$$

This ensures:

$$\mathbb{E}_t^P[S_{t+1}] = \mathbb{E}_t^P[S_t e^{r_{t+1}}] = S_t e^{\mu_{t+1}}$$

**Gaussian component:**

$$z_{t+1} = \sqrt{h_{z,t+1}}\varepsilon_{z,t+1}, \quad \varepsilon_{z,t+1} \sim N(0,1)$$

**Jump component (NIG distribution):**

$$y_{t+1}|\mathcal{F}_t \sim \text{NIG}(\alpha, \delta, h_{y,t+1})$$

where NIG = Normal Inverse Gaussian distribution.

---

#### 6.1.2 GARCH Dynamics for Gaussian Variance

$$h_{z,t+1} = w_z + b_z h_{z,t} + \frac{a_z}{h_{z,t}}(z_t - c_z h_{z,t})^2$$

**Parameters:**

- $w_z > 0$: baseline variance
- $0 < b_z < 1$: persistence
- $a_z > 0$: shock sensitivity
- $c_z$: leverage effect

---

#### 6.1.3 Dynamics for Jump Intensity

$$h_{y,t+1} = w_y + b_y h_{y,t} + \frac{a_y}{h_{z,t}}(z_t - c_y h_{z,t})^2$$

**Key insight:** Jump intensity depends on:

- Past jump intensity ($b_y h_{y,t}$)
- Recent Gaussian shocks ($(z_t - c_y h_{z,t})^2$)

This captures time-varying jump risk.

---

### 6.2 Identification of Components

**Latent variables:** $y_t$ (jumps)

**Observable:** $r_t$ (returns)

Once the jump path $y_{1:t}$ is known, the Gaussian innovation is:

$$z_t = r_t - \mu_t + \xi_t - y_t$$

This allows updating both $h_{z,t+1}$ and $h_{y,t+1}$.

---

### 6.3 Particle Filter Implementation

**Step 1: Compute Next Period Variances**

Given $(z_t^{(i)}, h_{z,t}^{(i)}, h_{y,t}^{(i)})$ on path $i$:

$$h_{z,t+1}^{(i)} = w_z + b_z h_{z,t}^{(i)} + \frac{a_z}{h_{z,t}^{(i)}}(z_t^{(i)} - c_z h_{z,t}^{(i)})^2$$

$$h_{y,t+1}^{(i)} = w_y + b_y h_{y,t}^{(i)} + \frac{a_y}{h_{z,t}^{(i)}}(z_t^{(i)} - c_y h_{z,t}^{(i)})^2$$

Set:

$$\xi_{t+1}^{(i)} = \frac{1}{2}h_{z,t+1}^{(i)} + \Pi_M(1)h_{y,t+1}^{(i)}$$

$$\mu_{t+1}^{(i)} = r_{t+1} + \lambda_M h_{z,t+1}^{(i)} + \gamma_M h_{y,t+1}^{(i)}$$

**Step 2: Simulate Jumps**

$$y_{t+1}^{(i)}|r_{1:t}, y_{1:t}^{(i)} \sim \text{NIG}(\alpha, \delta, h_{y,t+1}^{(i)})$$

**NIG density:**

$$f_{NIG}(x; \alpha, \delta, \lambda) = \frac{\alpha\delta K_1(\alpha\sqrt{\delta^2 + x^2})}{\pi\sqrt{\delta^2 + x^2}}e^{\delta\gamma + \beta x}$$

where $K_1$ is the modified Bessel function of the second kind.

**Step 3: Compute Gaussian Innovation**

Since $r_{t+1} = \mu_{t+1} - \xi_{t+1} + z_{t+1} + y_{t+1}$:

$$z_{t+1}^{(i)} = r_{t+1} - \mu_{t+1}^{(i)} + \xi_{t+1}^{(i)} - y_{t+1}^{(i)}$$

**Step 4: Compute Observation Density**

Since $r_{t+1} = \mu_{t+1} - \xi_{t+1} + z_{t+1} + y_{t+1}$ and $z_{t+1}|{\cal F}_t \sim N(0, h_{z,t+1})$:

$$f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(i)}) = \phi(r_{t+1}; \mu_{t+1}^{(i)} - \xi_{t+1}^{(i)} + y_{t+1}^{(i)}, h_{z,t+1}^{(i)})$$

where $\phi(x; \mu, \sigma^2)$ is the Gaussian density with mean $\mu$ and variance $\sigma^2$.

**Step 5: Update Importance Weights**

$$\omega_{1:t+1}^{(i)} = \frac{f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(i)})}{\sum_{j=1}^n f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(j)})}$$

**Step 6: Filtered Values**

$$\hat{h}_{z,t+1} = \sum_{i=1}^n h_{z,t+1}^{(i)}\omega_{1:t+1}^{(i)}$$

$$\hat{h}_{y,t+1} = \sum_{i=1}^n h_{y,t+1}^{(i)}\omega_{1:t+1}^{(i)}$$

$$\hat{z}_{t+1} = \sum_{i=1}^n z_{t+1}^{(i)}\omega_{1:t+1}^{(i)}$$

$$\hat{y}_{t+1} = \sum_{i=1}^n y_{t+1}^{(i)}\omega_{1:t+1}^{(i)}$$

**Step 7: Resampling with Continuous Method**

The resampling weights are:

$$w_{1:t+1}^{(i)} = \frac{f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(i)})f(y_{t+1}^{(i)}|r_{1:t}, y_{1:t}^{(i)})}{\sum_{j=1}^n f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(j)})f(y_{t+1}^{(j)}|r_{1:t}, y_{1:t}^{(j)})}$$

Apply continuous sequential importance resampling (Malik and Pitt, 2011) to:

- Smooth the likelihood function
- Enable gradient-based optimization
- Maintain particle diversity

---

### 6.4 Log-Likelihood Computation

$$\mathcal{L}_{1:t+1} = \log f(r_{t+1}|r_{1:t}) + \mathcal{L}_{1:t}$$

$$= \log \int_{\mathbb{R}^t} f(r_{t+1}, y_{1:t+1}|r_{1:t})dy_{1:t+1} + \mathcal{L}_{1:t}$$

$$= \log \int_{\mathbb{R}^t} f(r_{t+1}|r_{1:t}, y_{1:t+1})f(y_{t+1}|r_{1:t}, y_{1:t})f(y_{1:t}|r_{1:t})dy_{1:t} + \mathcal{L}_{1:t}$$

$$\approx \log \frac{1}{n}\sum_{i=1}^n f(r_{t+1}|r_{1:t}, y_{1:t+1}^{(i)})f(y_{t+1}^{(i)}|r_{1:t}, y_{1:t}^{(i)}) + \mathcal{L}_{1:t}$$

$$= \log \frac{1}{n}\sum_{i=1}^n \delta_{1:t+1}^{(i)} + \mathcal{L}_{1:t}$$

---

## 7. Calibration vs. Filtering

### 7.1 Calibration Approach

Minimize the distance between model prices and observed prices without accounting for time-dependence:

$$Q(u_{1:T}, \Theta) = \sum_{t=1}^T \sum_{i=1}^{n_t} (o_{t,i}^{\text{model}}(u_t; \Theta) - o_{t,i}^{\text{obs}})^2$$

**Characteristics:**

- Cross-sectional fit at each time point
- Ignores temporal dynamics
- Simple optimization problem
- Can overfit when $n_t$ (number of observations per day) is small

---

### 7.2 Filtering Approach

Uses the full time-series structure:

$$\hat{\Theta} = \arg\max \sum_{t=1}^T \log f(o_t|o_{1:t-1}; \Theta)$$

**Characteristics:**

- Accounts for temporal dependence
- Uses state-space dynamics
- More complex optimization (non-smooth likelihood)
- Better out-of-sample performance
- Provides filtered estimates of latent variables

---

### 7.3 Comparison

| Aspect | Calibration | Filtering |
|--------|-------------|-----------|
| **Time structure** | Ignored | Exploited |
| **Overfitting risk** | High (small $n_t$) | Lower |
| **Computational cost** | Lower | Higher |
| **Latent variables** | Point estimate per period | Full distribution |
| **Out-of-sample** | Weaker | Stronger |

---

## 8. Key Takeaways

### 8.1 When to Use Particle Filters

**Ideal for:**

- Non-linear state-space models
- Non-Gaussian distributions
- Complex dynamics
- When Kalman filter doesn't apply

**Challenges:**

- High computational cost
- Curse of dimensionality
- Non-smooth likelihood (resampling)
- Particle degeneracy

---

### 8.2 Critical Design Choices

1. **Number of particles:** Trade-off between accuracy and computation
2. **Resampling method:** Multinomial vs. continuous (Malik-Pitt)
3. **Proposal density:** Use model transition density
4. **Frequency of resampling:** Every step vs. adaptive

---

### 8.3 Best Practices

- Use at least 10,000-25,000 particles for financial applications
- Monitor effective sample size to detect degeneracy
- Use continuous resampling when optimizing parameters
- Combine with realized variance when available (stochastic volatility)
- Validate with simulated data before applying to real data

---

### 8.4 Extensions and Variations

- **Auxiliary particle filter:** Look ahead to next observation
- **Rao-Blackwellized particle filter:** Integrate out some states analytically
- **Particle MCMC:** Combine with Bayesian inference
- **Ensemble Kalman filter:** Hybrid for high dimensions

---

## 9. Summary of Key Formulas

### 9.1 Importance Weights (Propagation)

$$\omega_{1:t+1}^{(i)} = \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})}{\sum_{j=1}^n f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(j)})}$$

---

### 9.2 Resampling Weights

$$w_{1:t+1}^{(i)} = \frac{f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(i)})f(u_{t+1}^{(i)}|o_{1:t}, u_{1:t}^{(i)})}{\sum_{j=1}^n f(o_{t+1}|o_{1:t}, u_{1:t+1}^{(j)})f(u_{t+1}^{(j)}|o_{1:t}, u_{1:t}^{(j)})}$$

---

### 9.3 Filtered Estimates

$$\hat{u}_{t+1} = \sum_{i=1}^n u_{t+1}^{(i)}\omega_{1:t+1}^{(i)}$$

$$\hat{\sigma}_{t+1}^2 = \sum_{i=1}^n (u_{t+1}^{(i)} - \hat{u}_{t+1})^2\omega_{1:t+1}^{(i)}$$

---

### 9.4 Log-Likelihood

$$\mathcal{L}_{1:T}(\Theta) = \sum_{t=1}^T \log \frac{1}{n}\sum_{i=1}^n f(o_t|o_{1:t-1}, u_{1:t}^{(i)})f(u_t^{(i)}|o_{1:t-1}, u_{1:t-1}^{(i)})$$

---

**End of Lecture Notes**
