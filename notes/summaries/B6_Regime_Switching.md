# Regime Switching Model and EM Algorithm

## 1. The Financial Problem: Regimes

* **The Concept:** Financial markets don't behave the same way all the time. They switch between "Regimes" (e.g.,
  Calm/Bull vs. Turbulent/Bear).
* **The Model:** The return $y_t$ depends on a **latent** (hidden) state $s_t$.
  > $y_t = \mu_{s_t} + \sigma_{s_t}Z_t$
* **The Structure:** The hidden states follow a **Markov Chain**. To know the probability of being in a Bull market
  tomorrow, we only need to know if we are in a Bull market today (Transition Matrix $P$).

![img.png](img.png)

---

## 2. The Computational Hurdle

* **The Goal:** We want to find the parameters $\theta$ (means $\mu$, vols $\sigma$, transitions $P$) that maximize the
  likelihood of the data.
* **The Problem:** We don't know the history of states $s_{1:T}$. To calculate the exact likelihood, we would have to
  sum over **every possible sequence** of states.
* **The Scale:** If there are $k$ states and $T$ days, there are $k^T$ combinations. For $T=100$, this is impossible to
  compute.
* **The Solution:** The **EM Algorithm**.

---

## 3. The EM Algorithm (Expectation-Maximization)

This is an iterative method to find parameters when you have missing data (the missing data here are the *states*).

### The Two-Step Loop:

1. **E-Step (Expectation):** Assume the current parameters $\lambda^{(m)}$ are correct. Use them to calculate the
   probability of being in every state at every time $t$. (This gives us the "expected" complete likelihood, or *
   *Q-Function**).
2. **M-Step (Maximization):** Use those probabilities to calculate new, better parameters $\lambda^{(m+1)}$.

**Key Guarantee:** The likelihood $\mathcal{L}$ never decreases. It climbs the hill until it hits a peak (local
maximum).

---

## 4. The "Engine": Forward-Backward Algorithm (E-Step)

To perform the E-Step efficiently (avoiding the $k^T$ problem), we use two recursive variables.

* **Forward Variable ($\alpha_t$):** The probability of seeing the data up to now ($y_{1:t}$) and ending up in
  state $i$.
    * *Direction:* Recursive from $t=1 \to T$.
* **Backward Variable ($\beta_t$):** The probability of seeing the *future* data ($y_{t+1:T}$) given we are currently in
  state $i$.
    * *Direction:* Recursive from $t=T \to 1$.

### The Result: Smoothed Probabilities ($\gamma_t$)

By multiplying $\alpha$ and $\beta$, we get the "Smoothed Probability":
> $\gamma_t(i) = \mathbb{P}(s_t=i \mid \text{ALL data } y_{1:T})$

This tells us: "Given everything we know about the whole history, what is the probability we were in a Bear market on
day $t$?"

---

## 5. The Update Formulas (M-Step)

Once we have the smoothed probabilities ($\gamma_t$), updating the parameters is intuitive. The formulas are simply *
*Weighted Averages**.

* **New Mean $\mu_i$:** The average of all returns $y_t$, weighted by the probability that the market was in state $i$
  at time $t$.
* **New Variance $\sigma_i^2$:** The weighted variance of returns.
* **New Transitions $p_{ij}$:** The expected number of times we switched from $i$ to $j$, divided by the expected time
  spent in $i$.

---

## 6. Decoding: The Viterbi Algorithm

There is a subtle difference between "Smoothing" and "Decoding."

* **Smoothing ($\gamma_t$):** Gives the marginal probability for *each day independently*. (e.g., "Day 5 had a 60%
  chance of being Bull").
* **Viterbi ($s^*$):** Finds the **single most likely sequence** of states. (e.g., "The most probable path is Bull $\to$
  Bull $\to$ Bear...").
* **Mechanism:** Viterbi replaces the "Sum" in the forward algorithm with a **"Max"**. It keeps track of the best path
  leading to each state.

---

## 7. Summary Checklist

| Concept                   | Definition/Role                                                               |
|:--------------------------|:------------------------------------------------------------------------------|
| **Observed Likelihood**   | Hard to calculate directly (sum over $k^T$ paths).                            |
| **Complete Likelihood**   | Easy to calculate (if we knew the states).                                    |
| **Q-Function**            | The expectation of the Complete Likelihood. We maximize this.                 |
| **$\alpha_t$ (Forward)**  | Prob of data history + current state.                                         |
| **$\beta_t$ (Backward)**  | Prob of future data given current state.                                      |
| **$\gamma_t$ (Smoothed)** | $\propto \alpha_t \times \beta_t$. Used for parameter updates.                |
| **Underflow**             | A coding risk. $\alpha$ and $\beta$ get tiny. You must normalize or use logs. |