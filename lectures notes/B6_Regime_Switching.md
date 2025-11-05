# Regime Switching Model and EM Algorithm

---

## 1. The Model

### 1.1 Basic Model Specification

**Time series of returns:**

$$y_t = \mu_{s_t} + \sigma_{s_t}Z_t$$

**Where:**

- $s_t \in \{1, 2, \ldots, k\}$ is the state (regime) prevailing at time $t$
- $Z_{1:T}$ is a set of independent standard normal random variables
- $\mu_1, \ldots, \mu_k, \sigma_1, \ldots, \sigma_k$ are parameters to be estimated

---

### 1.2 Hidden Markov Chain Structure

The unobservable regimes $s_{1:T}$ follow a time homogeneous Markov chain with:

**Entry law (initial distribution):**

$$\mathbb{P}[s_1 = i] = \pi_i$$

**Transition probabilities:**

$$\mathbb{P}[s_{t+1} = j | s_t = i] = p_{ij}$$

**Note:** With $k$ regimes, there are $k(k-1)$ transition probabilities to be estimated (since $\sum_{j=1}^k p_{ij} = 1$ for each $i$).

---

### 1.3 Parameter Sets

Let:

- $\theta = (\mu_1, \ldots, \mu_k, \sigma_1, \ldots, \sigma_k)$ - regime-specific parameters
- $P = (p_{ij})_{i,j \in \{1,2,\ldots,k\}}$ - transition matrix
- $\lambda = (\theta, P, \pi)$ - complete parameter set

**Total number of parameters:** $2k + k(k-1) + k - 1 = k^2 + 2k - 1$

**Parameter count by number of regimes:**

| $k$ | # parameters |
|-----|--------------|
| 2 | 7 |
| 3 | 14 |
| 4 | 23 |
| 10 | 119 |

---

### 1.4 Likelihood Function

#### Conditional Density of Returns

Given the regime $s_t = i$:

$$f(y_t|s_t = i; \theta) = \frac{1}{\sqrt{2\pi}}\frac{1}{\sigma_i}\exp\left(-\frac{1}{2}\left(\frac{y_t - \mu_i}{\sigma_i}\right)^2\right)$$

**Key properties:**

- $f(y_t|y_{1:t-1}, s_{1:t}; \theta) = f(y_t|s_t; \theta)$ (Markov property)
- $f(s_t|y_{1:t-1}, s_{1:t-1}; P) = p_{ij}$ where $s_{t-1} = i$

**Note 2:** If noise terms are not Gaussian, simply adapt the conditional density function.

**Note 3:** Extensions exist where transition probabilities depend on observable variables.

---

#### Joint Density Function

The joint "density" function of $y_{1:T}$ and $s_{1:T}$ is:

$$f(y_{1:T}, s_{1:T}; \lambda) = \prod_{t=1}^T f(y_t|y_{1:t-1}, s_{1:t})f(s_t|y_{1:t-1}, s_{1:t-1})$$

$$= \left(\prod_{t=2}^T f(y_t|s_t; \theta)f(s_t|s_{t-1}; P)\right) f(y_1|s_1; \theta)\pi_{s_1}$$

Expanding further:

$$\log f(y_{1:T}, s_{1:T}; \lambda) = \sum_{t=1}^T \log f(y_t|s_t; \theta) + \sum_{t=2}^T \log f(s_t|s_{t-1}; P) + \log f(s_1; \pi)$$

---

#### The Computational Challenge

The log-likelihood based on observed data:

$$\mathcal{L}(\lambda|y_{1:T}) = \log f(y_{1:T}; \lambda) = \log \sum_{s_1=1}^k \cdots \sum_{s_T=1}^k f(y_{1:T}, s_{1:T}; \lambda)$$

This requires summing over $k^T$ terms - **numerically unfeasible!**

**Example with $k=2$:**

| $T$ | # terms |
|-----|---------|
| 50 | $2^{50} \approx 10^{15}$ |
| 250 | $2^{250} \approx 10^{75}$ |
| 500 | $2^{500} \approx 10^{150}$ |

**Need another approach!**

---

## 2. EM Algorithm Theory

### 2.1 Overview and Motivation

The EM algorithm finds (locally) maximum likelihood parameters when:

- Equations cannot be solved directly
- Models involve latent variables in addition to unknown parameters
- There are missing values among the data
- The model can be formulated more simply by assuming additional unobserved data points

---

### 2.2 Complete vs Observed Likelihood

**Complete-data log-likelihood:**

$$\mathcal{L}(\lambda|y_{1:T}, s_{1:T}) = \log f(y_{1:T}, s_{1:T}; \lambda)$$

**Observed-data log-likelihood:**

$$\mathcal{L}(\lambda|y_{1:T}) = \log f(y_{1:T}; \lambda)$$

The EM algorithm maximizes $Q(\lambda, \lambda^{(m-1)})$ iteratively, which in turn maximizes $\mathcal{L}(\lambda|y_{1:T})$.

---

### 2.3 The Two Steps

Let $\lambda^{(0)}$ be an initial parameter set.

**E-step (Expectation):**

Compute the expected complete log-likelihood given observed data and current parameters:

$$Q(\lambda, \lambda^{(m-1)}) = \mathbb{E}^{\mathbb{P}}\left[\log f(y_{1:T}, s_{1:T}; \lambda) \big| y_{1:T}, \lambda^{(m-1)}\right]$$

**M-step (Maximization):**

$$\lambda^{(m)} = \arg\max_\lambda Q(\lambda, \lambda^{(m-1)})$$

---

### 2.4 Why Maximizing Q Improves L (Proof Sketch)

**Step 1:** Note that the conditional density of states given returns is:

$$f(s_{1:T}|y_{1:T}; \lambda) = \frac{f(y_{1:T}, s_{1:T}; \lambda)}{f(y_{1:T}; \lambda)}$$

Therefore:

$$f(y_{1:T}; \lambda) = \frac{f(y_{1:T}, s_{1:T}; \lambda)}{f(s_{1:T}|y_{1:T}; \lambda)}$$

Taking logarithms:

$$\mathcal{L}(\lambda|y_{1:T}) = \log f(y_{1:T}, s_{1:T}; \lambda) - \log f(s_{1:T}|y_{1:T}; \lambda)$$

**Step 2:** Multiply by $f(s_{1:T}|y_{1:T}; \lambda^{(m)})$ and sum over all paths $s_{1:T}$:

$$\mathcal{L}(\lambda|y_{1:T}) = \sum_{s_{1:T}} \mathcal{L}(\lambda|y_{1:T})f(s_{1:T}|y_{1:T}; \lambda^{(m)})$$

$$= \mathbb{E}^{\mathbb{P}}\left[\log f(y_{1:T}, s_{1:T}; \lambda) \big| y_{1:T}, \lambda^{(m)}\right] - \mathbb{E}^{\mathbb{P}}\left[\log f(s_{1:T}|y_{1:T}; \lambda) \big| y_{1:T}, \lambda^{(m)}\right]$$

$$= Q(\lambda, \lambda^{(m)}) - H(\lambda, \lambda^{(m)})$$

**Step 3:** Since this holds for any $\lambda$:

$$\mathcal{L}(\lambda|y_{1:T}) - \mathcal{L}(\lambda^{(m)}|y_{1:T}) = Q(\lambda, \lambda^{(m)}) - Q(\lambda^{(m)}, \lambda^{(m)}) - (H(\lambda, \lambda^{(m)}) - H(\lambda^{(m)}, \lambda^{(m)}))$$

**Step 4:** By Jensen's inequality (applied to the log function):

$$H(\lambda, \lambda^{(m)}) - H(\lambda^{(m)}, \lambda^{(m)}) \leq 0$$

**Conclusion:**

$$\mathcal{L}(\lambda|y_{1:T}) - \mathcal{L}(\lambda^{(m)}|y_{1:T}) \geq Q(\lambda, \lambda^{(m)}) - Q(\lambda^{(m)}, \lambda^{(m)})$$

If we choose $\lambda^{(m+1)}$ such that $Q(\lambda^{(m+1)}, \lambda^{(m)}) > Q(\lambda^{(m)}, \lambda^{(m)})$, then:

$$\mathcal{L}(\lambda^{(m+1)}|y_{1:T}) > \mathcal{L}(\lambda^{(m)}|y_{1:T})$$

**The EM algorithm guarantees the likelihood increases at each iteration!**

---

### 2.5 Important Notes

- The EM algorithm works not only for regime switching but for many contexts with latent variables
- There are cases where the EM algorithm does not work (non-convex problems, degeneracy)
- EM finds local maxima, not necessarily global maxima

---

## 3. Application to Regime Switching

### 3.1 E-Step: Computing Q

**Definition:**

$$Q(\lambda, \lambda^{(m-1)}) = \mathbb{E}^{\mathbb{P}}\left[\log f(y_{1:T}, s_{1:T}; \lambda) \big| y_{1:T}, \lambda^{(m-1)}\right]$$

**Expansion by definition of conditional expectation:**

$$= \sum_{s_1=1}^k \cdots \sum_{s_T=1}^k \log f(y_{1:T}, s_{1:T}; \lambda) f(s_{1:T}|y_{1:T}; \lambda^{(m-1)})$$

**By definition of conditional distributions:**

$$= \sum_{s_1=1}^k \cdots \sum_{s_T=1}^k \log f(y_{1:T}, s_{1:T}; \lambda) \frac{f(y_{1:T}, s_{1:T}; \lambda^{(m-1)})}{f(y_{1:T}; \lambda^{(m-1)})}$$

**Using the decomposition of the joint density:**

$$\log f(y_{1:T}, s_{1:T}; \lambda) = \sum_{t=1}^T \log f(y_t|s_t; \theta) + \sum_{t=2}^T \log f(s_t|s_{t-1}; P) + \log f(s_1; \pi)$$

**Therefore:**

$$f(y_{1:T}, \lambda^{(m-1)})Q(\lambda, \lambda^{(m-1)})$$

$$= \sum_{j=1}^k \sum_{t=1}^T \log f(y_t|s_t = j; \theta) f(y_{1:T}, s_t = j; \lambda^{(m-1)})$$

$$+ \sum_{j=1}^k \sum_{i=1}^k \sum_{t=2}^T (\log p_{ij}) f(y_{1:T}, s_{t-1} = i, s_t = j; \lambda^{(m-1)})$$

$$+ \sum_{i=1}^k (\log \pi_i) f(y_{1:T}, s_1 = i; \lambda^{(m-1)})$$

**Key observation:** The three lines depend on different parameter sets, so we can optimize them separately!

---

### 3.2 M-Step: Parameter Updates

#### 3.2.1 Initial Probabilities $\pi_i$

**Maximize:**

$$\sum_{i=1}^k (\log \pi_i) \frac{f(y_{1:T}, s_1 = i; \lambda^{(m-1)})}{f(y_{1:T}; \lambda^{(m-1)})}$$

**Subject to:** $\sum_{i=1}^k \pi_i = 1$

**Solution:**

$$\pi_i^{(m)} = \frac{f(y_{1:T}, s_1 = i; \lambda^{(m-1)})}{f(y_{1:T}; \lambda^{(m-1)})} = f(s_1 = i|y_{1:T}; \lambda^{(m-1)})$$

---

#### 3.2.2 Transition Probabilities $p_{ij}$

**Maximize:**

$$\sum_{j=1}^k \sum_{i=1}^k \sum_{t=2}^T (\log p_{ij}) \frac{f(y_{1:T}, s_{t-1} = i, s_t = j; \lambda^{(m-1)})}{f(y_{1:T}; \lambda^{(m-1)})}$$

**Subject to:** $\sum_{j=1}^k p_{ij} = 1$ for $i = 1, \ldots, k$

**Solution:**

$$p_{ij}^{(m)} = \frac{\sum_{t=2}^T f(y_{1:T}, s_{t-1} = i, s_t = j; \lambda^{(m-1)})}{\sum_{t=2}^T f(y_{1:T}, s_{t-1} = i; \lambda^{(m-1)})}$$

---

#### 3.2.3 Mean and Variance Parameters

**Maximize:**

$$\sum_{j=1}^k \sum_{t=1}^T \log f(y_t|s_t = j; \theta) f(y_{1:T}, s_t = j; \lambda^{(m-1)})$$

For regime $\ell$, this becomes:

$$\sum_{t=1}^T \left[-\log \sigma_\ell - \frac{1}{2}\left(\frac{y_t - \mu_\ell}{\sigma_\ell}\right)^2\right] f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})$$

**Gradient with respect to $\mu_\ell$:**

$$\frac{\partial Q}{\partial \mu_\ell} \propto \sum_{t=1}^T \left(\frac{y_t - \mu_\ell}{\sigma_\ell^2}\right) f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})$$

**Setting to zero:**

$$\mu_\ell^{(m)} = \frac{\sum_{t=1}^T y_t f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})}{\sum_{t=1}^T f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})}$$

**Gradient with respect to $\sigma_\ell^2$:**

$$\frac{\partial Q}{\partial \sigma_\ell^2} \propto \sum_{t=1}^T \left(-\frac{1}{2\sigma_\ell^2} + \frac{1}{2}\frac{(y_t - \mu_\ell)^2}{(\sigma_\ell^2)^2}\right) f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})$$

**Setting to zero:**

$$(\sigma_\ell^{(m)})^2 = \frac{\sum_{t=1}^T (y_t - \mu_\ell^{(m)})^2 f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})}{\sum_{t=1}^T f(y_{1:T}, s_t = \ell; \lambda^{(m-1)})}$$

**Interpretation:** These are weighted sample means and variances, where weights are the probabilities of being in regime $\ell$ at time $t$.

---

## 4. Forward-Backward Algorithm

The M-step requires computing quantities like $f(y_{1:T}, s_t = i; \lambda)$. We need efficient algorithms!

### 4.1 Forward Algorithm

**Definition:**

$$\alpha_i(t; \lambda) = f(y_{1:t}, s_t = i; \lambda)$$

This is the joint probability of observing returns $y_{1:t}$ and being in state $i$ at time $t$.

**Key property:** The log-likelihood can be computed as:

$$\mathcal{L}(\lambda) = \log f(y_{1:T}; \lambda) = \log \sum_{i=1}^k f(y_{1:T}, s_T = i; \lambda) = \log \sum_{i=1}^k \alpha_i(T; \lambda)$$

**Numerically feasible!** Only requires $k \times T$ computations instead of $k^T$.

---

#### Forward Recursion

**Initialization ($t=1$):**

$$\alpha_i(1) = f(y_1, s_1 = i) = f(y_1|s_1 = i)\pi_i$$

**Recursion ($t = 2, \ldots, T$):**

Starting from the definition:

$$\alpha_j(t) = f(y_{1:t}, s_t = j)$$

Sum over possible previous states:

$$= \sum_{i=1}^k f(y_{1:t}, s_t = j, s_{t-1} = i)$$

Apply conditional probability:

$$= \sum_{i=1}^k f(y_t|y_{1:t-1}, s_t = j, s_{t-1} = i) \cdot f(s_t = j|y_{1:t-1}, s_{t-1} = i) \cdot f(y_{1:t-1}, s_{t-1} = i)$$

Use Markov properties:

$$= f(y_t|s_t = j) \sum_{i=1}^k p_{ij} \alpha_i(t-1)$$

**Forward Algorithm Summary:**

1. **Initialize:** $\alpha_i(1) = f(y_1|s_1 = i)\pi_i$
2. **For $t = 2$ to $T$:** $\alpha_j(t) = f(y_t|s_t = j)\sum_{i=1}^k p_{ij}\alpha_i(t-1)$
3. **Likelihood:** $\mathcal{L}(\lambda) = \log\sum_{i=1}^k \alpha_i(T)$

---

### 4.2 Backward Algorithm

**Definition:**

$$\beta_i(t; \lambda) = f(y_{t+1:T}|s_t = i; \lambda)$$

This is the conditional probability of observing future returns $y_{t+1:T}$ given state $i$ at time $t$.

**Alternative likelihood computation:**

$$\mathcal{L}(\lambda) = \log \sum_{i=1}^k f(y_{1:T}, s_1 = i; \lambda)$$

$$= \log \sum_{i=1}^k f(y_{2:T}|y_1, s_1 = i) f(y_1|s_1 = i) \pi_i$$

$$= \log \sum_{i=1}^k \beta_i(1) f(y_1|s_1 = i) \pi_i$$

---

#### Backward Recursion

**Initialization ($t=T$):**

$$\beta_i(T) = 1$$

(There are no future observations after time $T$)

**Recursion ($t = T-1, T-2, \ldots, 1$):**

Starting from:

$$\beta_i(t-1) = f(y_{t:T}|s_{t-1} = i)$$

Sum over possible next states:

$$= \sum_{j=1}^k f(y_{t:T}, s_t = j|s_{t-1} = i)$$

Decompose:

$$= \sum_{j=1}^k f(y_{t+1:T}|y_t, s_t = j, s_{t-1} = i) \cdot f(y_t|s_t = j, s_{t-1} = i) \cdot f(s_t = j|s_{t-1} = i)$$

Use independence properties:

$$= \sum_{j=1}^k \beta_j(t) f(y_t|s_t = j) p_{ij}$$

**Backward Algorithm Summary:**

1. **Initialize:** $\beta_i(T) = 1$
2. **For $t = T-1$ down to $1$:** $\beta_i(t-1) = \sum_{j=1}^k \beta_j(t) f(y_t|s_t = j) p_{ij}$

---

### 4.3 Smoothed State Probabilities (Gamma)

**Definition:**

$$\gamma_i(t; \lambda) = f(s_t = i|y_{1:T}; \lambda)$$

This is the smoothed probability of being in state $i$ at time $t$ given **all observations**.

**Relationship with forward and backward:**

Starting from Bayes' theorem:

$$\gamma_i(t) = \frac{f(y_{1:T}|s_t = i)f(s_t = i)}{f(y_{1:T})}$$

Decompose the numerator:

$$= \frac{f(y_{1:t}|s_t = i) f(y_{t+1:T}|s_t = i) f(s_t = i)}{f(y_{1:T})}$$

Recognize:

$$= \frac{f(y_{1:t}, s_t = i) f(y_{t+1:T}|s_t = i)}{\sum_{j=1}^k f(y_{1:t}, s_t = j) f(y_{t+1:T}|s_t = j)}$$

**Final formula:**

$$\gamma_i(t) = \frac{\alpha_i(t) \beta_i(t)}{\sum_{j=1}^k \alpha_j(t) \beta_j(t)}$$

**Important properties:**

- $\sum_{i=1}^k \gamma_i(t) = 1$ (probabilities sum to 1)
- Uses information from both past and future observations
- More accurate than filtered probabilities $f(s_t = i|y_{1:t})$

**Numerical Stability: Normalized Gamma**

To avoid numerical overflow/underflow, normalize:

$$\gamma_i(t) = \frac{\frac{\alpha_i(t)}{\sum_\ell \alpha_\ell(t)} \cdot \frac{\beta_i(t)}{\sum_\ell \beta_\ell(t)}}{\sum_{j=1}^k \frac{\alpha_j(t)}{\sum_\ell \alpha_\ell(t)} \cdot \frac{\beta_j(t)}{\sum_\ell \beta_\ell(t)}}$$

---

### 4.4 Joint Smoothed Probabilities (Delta)

**Definition:**

$$\delta_{ij}(t; \lambda) = f(s_{t-1} = i, s_t = j|y_{1:T}; \lambda)$$

This is the probability of transitioning from state $i$ to state $j$ between times $t-1$ and $t$.

**Derivation:**

By Bayes:

$$\delta_{ij}(t) = \frac{f(y_{1:T}, s_{t-1} = i, s_t = j)}{f(y_{1:T})}$$

Decompose the joint:

$$= \frac{f(y_{t+1:T}|y_{1:t}, s_{t-1} = i, s_t = j) \cdot f(y_t|y_{1:t-1}, s_{t-1} = i, s_t = j) \cdot f(s_t = j|y_{1:t-1}, s_{t-1} = i) \cdot f(y_{1:t-1}, s_{t-1} = i)}{f(y_{1:T})}$$

Use Markov properties:

$$= \frac{\beta_j(t) \cdot f(y_t|s_t = j) \cdot p_{ij} \cdot \alpha_i(t-1)}{\sum_{i'=1}^k \sum_{j'=1}^k f(y_{1:T}, s_{t-1} = i', s_t = j')}$$

**Final formula:**

$$\delta_{ij}(t) = \frac{\beta_j(t) f(y_t|s_t = j) p_{ij} \alpha_i(t-1)}{\sum_{i'=1}^k \sum_{j'=1}^k \beta_{j'}(t) f(y_t|s_t = j') p_{i'j'} \alpha_{i'}(t-1)}$$

**Note:** $\sum_{i=1}^k \delta_{ij}(t) = \gamma_j(t)$ (sum over previous states gives marginal)

---

### 4.5 Complete M-Step Formulas

Using $\gamma$ and $\delta$:

**Initial probabilities:**

$$\pi_i^{(m)} = \gamma_i(1; \lambda^{(m-1)})$$

**Transition probabilities:**

$$p_{ij}^{(m)} = \frac{\sum_{t=2}^T \delta_{ij}(t; \lambda^{(m-1)})}{\sum_{t=1}^{T-1} \gamma_i(t; \lambda^{(m-1)})}$$

**Interpretation:** Expected number of $i \to j$ transitions / Expected number of times in state $i$.

**Mean parameters:**

$$\mu_i^{(m)} = \frac{\sum_{t=1}^T y_t \gamma_i(t; \lambda^{(m-1)})}{\sum_{t=1}^T \gamma_i(t; \lambda^{(m-1)})}$$

**Variance parameters:**

$$(\sigma_i^{(m)})^2 = \frac{\sum_{t=1}^T (y_t - \mu_i^{(m)})^2 \gamma_i(t; \lambda^{(m-1)})}{\sum_{t=1}^T \gamma_i(t; \lambda^{(m-1)})}$$

---

## 5. Viterbi Algorithm (Most Likely Path)

### 5.1 Different Approaches to State Estimation

**Filtered estimate (using information up to time $t$):**

$$\tilde{s}_t = \arg\max_j f(s_t = j|y_{1:t})$$

**Smoothed estimate (using all information):**

$$s_t^* = \arg\max_j f(s_t = j|y_{1:T}) = \arg\max_j \gamma_j(t)$$

**Viterbi (most likely path):**

$$\hat{s}_{1:T} = \arg\max_{s_{1:T}} f(s_{1:T}|y_{1:T}; \lambda)$$

**The Viterbi approach is preferred because:**

- It considers the dynamics of regime transitions
- It finds a globally coherent path (not just pointwise maxima)
- It respects transition probabilities

---

### 5.2 Dynamic Programming Approach

Since $f(y_{1:T}; \lambda)$ is constant with respect to $s_{1:T}$:

$$\hat{s}_{1:T} = \arg\max_{s_{1:T}} f(s_{1:T}|y_{1:T}; \lambda) = \arg\max_{s_{1:T}} f(y_{1:T}, s_{1:T}; \lambda)$$

**Define:**

$$\phi_i(t) = \max_{s_1, \ldots, s_{t-1}} f(y_{1:t}, s_{1:t-1}, s_t = i) = f(y_{1:t}, \hat{s}_{1:t-1}, s_t = i)$$

This is the maximum probability of any path ending in state $i$ at time $t$.

---

### 5.3 Viterbi Recursion

**Initialization ($t=1$):**

$$\phi_i(1) = f(y_1, s_1 = i) = f(y_1|s_1 = i)\pi_i$$

**Forward recursion ($t = 2, \ldots, T$):**

$$\phi_j(t+1) = \max_{s_1, \ldots, s_t} f(y_{1:t+1}, s_{1:t}, s_{t+1} = j)$$

Factor and rearrange:

$$= \max_{s_1, \ldots, s_{t-1}} \max_{s_t} f(y_{t+1}|s_{t+1} = j) f(s_{t+1} = j|s_t) f(y_{1:t}, s_{1:t})$$

$$= f(y_{t+1}|s_{t+1} = j) \max_i \left[f(s_{t+1} = j|s_t = i) \max_{s_1, \ldots, s_{t-1}} f(y_{1:t}, s_{1:t-1}, s_t = i)\right]$$

**Recursion formula:**

$$\phi_j(t+1) = f(y_{t+1}|s_{t+1} = j) \max_i [p_{ij} \phi_i(t)]$$

**Also store the maximizing state:**

$$\psi_j(t+1) = \arg\max_i [p_{ij} \phi_i(t)]$$

**Backward traceback ($t = T, T-1, \ldots, 1$):**

First, find the most likely terminal state:

$$\hat{s}_T = \arg\max_i \phi_i(T)$$

Then trace back:

$$\hat{s}_t = \psi_{\hat{s}_{t+1}}(t+1)$$

where $\psi_j(t+1)$ stores which state $i$ maximized the path to $j$ at time $t+1$.

---

### 5.4 Viterbi Algorithm Summary

1. **Initialize:** $\phi_i(1) = f(y_1|s_1 = i)\pi_i$ for all $i$
2. **Forward:** For $t = 2, \ldots, T$:
   - $\phi_j(t) = f(y_t|s_t = j) \max_i[p_{ij}\phi_i(t-1)]$
   - $\psi_j(t) = \arg\max_i[p_{ij}\phi_i(t-1)]$
3. **Traceback:**
   - $\hat{s}_T = \arg\max_i \phi_i(T)$
   - For $t = T-1, \ldots, 1$: $\hat{s}_t = \psi_{\hat{s}_{t+1}}(t+1)$

**Computational complexity:** $O(k^2 T)$ (much better than $k^T$!)

---

## 6. Complete EM Algorithm for Regime Switching

### 6.1 Algorithm Outline

**Input:**

- Returns $y_{1:T}$
- Number of regimes $k$
- Initial parameters $\lambda^{(0)}$
- Tolerance $\varepsilon$ and $\varepsilon^*$

**Repeat until convergence:**

**E-step:**

1. Run Forward algorithm → compute $\alpha_i(t)$ for all $i, t$
2. Run Backward algorithm → compute $\beta_i(t)$ for all $i, t$
3. Compute smoothed probabilities $\gamma_i(t)$ for all $i, t$
4. Compute joint probabilities $\delta_{ij}(t)$ for all $i, j, t$

**M-step:**

1. Update initial probabilities: $\pi_i^{(m)} = \gamma_i(1; \lambda^{(m-1)})$
2. Update transitions: $p_{ij}^{(m)} = \frac{\sum_{t=2}^T \delta_{ij}(t; \lambda^{(m-1)})}{\sum_{t=1}^{T-1} \gamma_i(t; \lambda^{(m-1)})}$
3. Update means: $\mu_i^{(m)} = \frac{\sum_{t=1}^T y_t \gamma_i(t; \lambda^{(m-1)})}{\sum_{t=1}^T \gamma_i(t; \lambda^{(m-1)})}$
4. Update variances: $(\sigma_i^{(m)})^2 = \frac{\sum_{t=1}^T (y_t - \mu_i^{(m)})^2 \gamma_i(t; \lambda^{(m-1)})}{\sum_{t=1}^T \gamma_i(t; \lambda^{(m-1)})}$

**Check convergence:**

- Compute $\|\lambda^{(m)} - \lambda^{(m-1)}\|$
- Compute $|\mathcal{L}(\lambda^{(m)}) - \mathcal{L}(\lambda^{(m-1)})|$
- If both below thresholds, stop

**Output:**

- Estimated parameters $\hat{\lambda}$
- Smoothed probabilities $\gamma_i(t)$
- Most likely path $\hat{s}_{1:T}$ (from Viterbi)

---

### 6.2 Stopping Criterion

The algorithm stops when:

$$\|\lambda^{(m)} - \lambda^{(m-1)}\| < \varepsilon \quad \text{and} \quad |\mathcal{L}(\lambda^{(m)}) - \mathcal{L}(\lambda^{(m-1)})| < \varepsilon^*$$

**Distance metric options:**

- **Euclidean:** $\|x\| = \sqrt{x^\top x}$
- **Maximum:** $\|x\| = \max(|x_i|)$
- **Relative:** $\|\lambda^{(m)} - \lambda^{(m-1)}\| = \sum \left(\frac{\lambda_i^{(m)} - \lambda_i^{(m-1)}}{\lambda_i^{(m-1)}}\right)^2$

**Important:** Be careful about order of magnitude differences between parameters (e.g., $10^{-6}$ vs $10^2$). The relative measure helps with this.

---

### 6.3 Practical Considerations

**Initialization strategies:**

- K-means clustering on returns
- Random initialization with multiple runs
- Grid search over parameter space
- Use prior knowledge about regimes

**Numerical stability:**

- Normalize $\alpha$ and $\beta$ at each time step
- Work in log-space when possible
- Check for degeneracy (variance → 0)

**Model selection:**

- **AIC:** $-2\mathcal{L}(\hat{\lambda}) + 2(k^2 + 2k - 1)$
- **BIC:** $-2\mathcal{L}(\hat{\lambda}) + (k^2 + 2k - 1)\log T$
- Compare models with different $k$

**Convergence:**

- Typically 20-100 iterations
- Likelihood should increase monotonically
- May converge to local optima

**Label switching:**

- Regimes are not identifiable (arbitrary labeling)
- Post-process to order by mean: $\mu_1 < \mu_2 < \ldots < \mu_k$

---

**End of Lecture Notes**
