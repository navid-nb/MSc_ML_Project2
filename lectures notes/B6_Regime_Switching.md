# Regime Switching Model and EM Algorithm

This lecture covers the statistical framework for **Regime Switching Models** (specifically Hidden Markov Models) and
the numerical methods required to estimate them, primarily the **Expectation-Maximization (EM) Algorithm**.

## 1. The Model

### 1.1 Basic Model Specification

We model a time series of returns where the distribution parameters change depending on an unobservable "state" or "
regime."

**Time series of returns:**

$$y_t = \mu_{s_t} + \sigma_{s_t}Z_t$$

**Where:**

- $y_t$: Observed return at time $t$.
- $s_t \in \{1, 2, \ldots, k\}$: The **latent state** (regime) prevailing at time $t$.
- $Z_t \sim \mathcal{N}(0,1)$: Independent standard normal noise.
- $\mu_1, \ldots, \mu_k$: Regime-specific means.
- $\sigma_1, \ldots, \sigma_k$: Regime-specific volatilities.

---

### 1.2 Hidden Markov Chain Structure

The unobservable regimes $s_{1:T}$ follow a first-order, time-homogeneous Markov chain.

**Entry law (Initial distribution):**

$$\mathbb{P}[s_1 = i] = \pi_i$$

**Transition probabilities:**

$$\mathbb{P}[s_{t+1} = j \mid s_t = i] = p_{ij}$$

**Constraints:**

- $\sum_{i=1}^k \pi_i = 1$
- $\sum_{j=1}^k p_{ij} = 1$ for all $i$.

---

### 1.3 Parameter Sets

We define the complete set of parameters $\lambda$:

- **Regime parameters:** $\theta = (\mu_1, \ldots, \mu_k, \sigma_1, \ldots, \sigma_k)$
- **Transition matrix:** $P = (p_{ij})_{i,j \in \{1,\ldots,k\}}$
- **Initial distribution:** $\pi = (\pi_1, \ldots, \pi_k)$

Total parameter count: $k^2 + 2k - 1$.

---

### 1.4 Likelihood Function

#### Conditional Density (Emission Probability)

The probability of observing $y_t$ given we are in state $i$:

$$f(y_t \mid s_t = i; \theta) = \frac{1}{\sqrt{2\pi}\sigma_i}\exp\left(-\frac{1}{2}\left(\frac{y_t - \mu_i}{\sigma_i}\right)^2\right)$$

#### The Computational Challenge

The likelihood of the observed data $y_{1:T}$ requires summing over **all possible state sequences**:

$$\mathcal{L}(\lambda \mid y_{1:T}) = \log f(y_{1:T}; \lambda) = \log \sum_{s_1=1}^k \cdots \sum_{s_T=1}^k \prod_{t=1}^T f(y_t \mid s_t) f(s_t \mid s_{t-1})$$

**Problem:** This sum involves $k^T$ terms.

- For $k=2, T=100$, terms $\approx 10^{30}$.
- Direct maximization is impossible.

**Solution:** The **EM Algorithm**.

---

## 2. EM Algorithm Theory

### 2.1 Overview

The **Expectation-Maximization (EM)** algorithm is an iterative method to find Maximum Likelihood Estimates (MLE) when
the model depends on unobserved latent variables (here, the states $s_t$).

### 2.2 Complete vs. Observed Likelihood

1. **Observed Likelihood:** $\mathcal{L}(\lambda) = \log f(y_{1:T} ; \lambda)$. Hard to maximize.
2. **Complete Likelihood:** $\log f(y_{1:T}, s_{1:T} ; \lambda)$. Easy to maximize if we knew $s_{1:T}$.

### 2.3 The Two Steps

Let $\lambda^{(m)}$ be the parameter estimates at iteration $m$.

**E-step (Expectation):**
Calculate the expected value of the *complete* log-likelihood, conditional on the observed data and current parameters.
We define this as the **Q-function**:

$$Q(\lambda, \lambda^{(m)}) = \mathbb{E}\left[\log f(y_{1:T}, s_{1:T}; \lambda) \mid y_{1:T}, \lambda^{(m)}\right]$$

**M-step (Maximization):**
Find the new parameters that maximize this expected likelihood:

$$\lambda^{(m+1)} = \arg\max_\lambda Q(\lambda, \lambda^{(m)})$$

**Convergence:**
The EM algorithm guarantees that the likelihood increases at every step:
$$\mathcal{L}(\lambda^{(m+1)}) \geq \mathcal{L}(\lambda^{(m)})$$

---

## 3. Application to Regime Switching

### 3.1 Decomposition of the Q-Function

The joint density of observations and states factorizes nicely:

$$f(y_{1:T}, s_{1:T}) = \pi_{s_1} \prod_{t=2}^T p_{s_{t-1}s_t} \prod_{t=1}^T f(y_t \mid s_t)$$

Taking the log and the expectation, $Q(\lambda, \lambda^{(m)})$ splits into three independent terms to maximize:

1. **Term for $\pi$:** $\sum_{i=1}^k \mathbb{P}(s_1=i \mid y_{1:T}) \log \pi_i$
2. **Term for $P$:** $\sum_{t=2}^T \sum_{i,j} \mathbb{P}(s_{t-1}=i, s_t=j \mid y_{1:T}) \log p_{ij}$
3. **Term for $\theta$:** $\sum_{t=1}^T \sum_{j=1}^k \mathbb{P}(s_t=j \mid y_{1:T}) \log f(y_t \mid s_t=j; \theta)$

### 3.2 M-Step Formulas (Analytical Solutions)

To perform the M-step, we need the probabilities of being in specific states given all data. Let's define these "
smoothed" probabilities (we calculate them in the E-step later):

- **Marginal probability:** $\gamma_t(i) = \mathbb{P}(s_t = i \mid y_{1:T}; \lambda^{(m)})$
- **Joint probability:** $\delta_t(i,j) = \mathbb{P}(s_{t-1} = i, s_t = j \mid y_{1:T}; \lambda^{(m)})$

Given these, the optimal parameters are simply weighted statistics:

**1. Initial Probabilities:**
$$\pi_i^{(m+1)} = \gamma_1(i)$$

**2. Transition Probabilities:**
$$p_{ij}^{(m+1)} = \frac{\sum_{t=2}^T \delta_t(i,j)}{\sum_{t=2}^T \gamma_{t-1}(i)}$$
*(Expected transitions from i to j / Expected time spent in i)*

**3. Means:**
$$\mu_i^{(m+1)} = \frac{\sum_{t=1}^T \gamma_t(i) y_t}{\sum_{t=1}^T \gamma_t(i)}$$
*(Weighted average of returns)*

**4. Variances:**
$$(\sigma_i^2)^{(m+1)} = \frac{\sum_{t=1}^T \gamma_t(i) (y_t - \mu_i^{(m+1)})^2}{\sum_{t=1}^T \gamma_t(i)}$$
*(Weighted variance of returns)*

---

## 4. The Forward-Backward Algorithm (E-Step)

To calculate $\gamma_t(i)$ and $\delta_t(i,j)$, we use the Forward-Backward algorithm. This avoids the $k^T$ complexity,
reducing it to $k^2 T$.

### 4.1 The Forward Variable ($\alpha$)

Definition: $\alpha_t(i) = f(y_{1:t}, s_t = i)$.
(The joint probability of observing data up to $t$ and ending in state $i$).

**Recursion:**

1. **Init:** $\alpha_1(i) = \pi_i f(y_1 \mid s_1=i)$
2. **Step:** $\alpha_t(j) = \left[ \sum_{i=1}^k \alpha_{t-1}(i) p_{ij} \right] f(y_t \mid s_t=j)$

*Note: The likelihood of the data is $\sum_{i=1}^k \alpha_T(i)$.*

### 4.2 The Backward Variable ($\beta$)

Definition: $\beta_t(i) = f(y_{t+1:T} \mid s_t = i)$.
(The conditional probability of future data given current state $i$).

**Recursion:**

1. **Init:** $\beta_T(i) = 1$
2. **Step:** $\beta_t(i) = \sum_{j=1}^k p_{ij} f(y_{t+1} \mid s_{t+1}=j) \beta_{t+1}(j)$

### 4.3 Computing Smoothed Probabilities

Combining Forward and Backward variables:

**Smoothed State Probability ($\gamma$):**
$$\gamma_t(i) = \frac{\alpha_t(i) \beta_t(i)}{\sum_{j=1}^k \alpha_t(j) \beta_t(j)}$$

**Smoothed Transition Probability ($\delta$):**
$$\delta_t(i,j) = \frac{\alpha_{t-1}(i) p_{ij} f(y_t \mid s_t=j) \beta_t(j)}{\sum_{u=1}^k \sum_{v=1}^k \alpha_{t-1}(u) p_{uv} f(y_t \mid s_t=v) \beta_t(v)}$$

*Note: The denominator in both cases is just the likelihood $f(y_{1:T})$.*

---

## 5. Viterbi Algorithm (Decoding)

The EM algorithm gives us parameters and marginal probabilities ($\gamma$). Sometimes we want the **single most likely
sequence of states**.

$$s^*_{1:T} = \arg\max_{s_{1:T}} \mathbb{P}(s_{1:T} \mid y_{1:T})$$

We use the **Viterbi Algorithm** (Dynamic Programming).

**Define $\phi_t(j)$:** The max probability of a path ending in state $j$ at time $t$.

**1. Initialization:**
$$\phi_1(i) = \pi_i f(y_1 \mid s_1=i)$$

**2. Recursion:**
$$\phi_t(j) = \max_{i} \left[ \phi_{t-1}(i) p_{ij} \right] \times f(y_t \mid s_t=j)$$
*Store the argument $i$ that maximized this in a "backpointer" matrix.*

**3. Traceback:**
Find state maximizing $\phi_T(i)$, then follow backpointers to $t=1$.

---

## 6. Complete Algorithm Summary

1. **Initialize** $\lambda^{(0)}$ (randomly or using K-means).
2. **Loop** until convergence:
    * **E-Step:**
        * Run **Forward** recursion to get $\alpha$.
        * Run **Backward** recursion to get $\beta$.
        * Compute **smoothed** probabilities $\gamma$ and $\delta$.
    * **M-Step:**
        * Update $\pi, P, \mu, \sigma$ using the analytical formulas (weighted averages).
    * **Check:**
        * Compute Log-Likelihood. If increase is small, **Stop**.
3. **Output:** Final parameters $\hat{\lambda}$ and smoothed states $\gamma_t$.
4. **Optional:** Run **Viterbi** to get the specific regime path.

### Practical Implementation Notes

* **Scaling:** $\alpha_t$ and $\beta_t$ decay to zero rapidly. In code, normalize them at each step $t$ (divide by sum)
  to prevent underflow, or work in log-space.
* **Local Optima:** EM finds local maxima. Run multiple times with different starting values.
