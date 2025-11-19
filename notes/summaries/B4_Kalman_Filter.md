# Kalman Filter

## 1. The Core Problem: Hidden Variables

* **The Goal:** We want to estimate a hidden, true state ($Z_t$) that we cannot see, based only on noisy
  observations ($Y_t$).
* **The Tool:** The **Kalman Filter**. It is the optimal estimator for systems that are **Linear** and **Gaussian**.
* **The Output:** Because the system is Gaussian, the filter produces a full probability density for the hidden state,
  summarized by just two numbers:
    1. **Point Estimate ($\hat{Z}_t$):** The best guess (conditional mean).
    2. **Precision ($P_t$):** The uncertainty (conditional covariance).

---

## 2. The Model: State-Space Representation

To use a Kalman Filter, you must fit your problem into two specific linear equations:

1. **State Equation (The Physics):** Describes how the hidden world evolves.
   > $Z_t = \mu + F Z_{t-1} + \text{noise}$
    * This is a linear regression of the state on its own past.

2. **Measurement Equation (The Sensor):** Describes how the hidden world generates observations.
   > $Y_t = d + H Z_t + \text{noise}$
    * This links the hidden state ($Z$) to the observed data ($Y$).

**Crucial Assumptions:**

* **Linearity:** Both equations must be linear.
* **Gaussianity:** All noises must be normally distributed.
* **Independence:** Measurement noise and state noise are independent.

---

## 3. The Algorithm: Predict $\to$ Update

The filter works in a recursive loop. You don't need the entire history of data; you just need the previous estimate and
the new data point.

### Step 1: Predict (Time Update)

* **Action:** Project the state and uncertainty forward in time using the physics model ($F$).
* **Result:** You get an *a priori* estimate ($Z_{t|t-1}$) and *a priori* uncertainty ($P_{t|t-1}$).
* **Innovation:** You also predict what the observation *should* be ($Y_{t|t-1}$). The difference between the actual
  observation and your prediction is the **Innovation** ($e_t$).

### Step 2: Update (Measurement Update)

* **Action:** Correct your prediction based on the new observation ($Y_t$).
* **The Kalman Gain ($K_t$):** This is the "magic number" that decides the weighting.
  > $Z_{new} = Z_{old} + K_t \times (\text{Innovation})$
* **Result:** You get the *a posteriori* (filtered) estimate ($Z_{t|t}$) and updated uncertainty ($P_{t|t}$).

---

## 4. The "Brain": Kalman Gain ($K_t$)

The Kalman Gain determines how much we trust the new data vs. our old model.

> $K_t \approx \frac{\text{State Uncertainty } (P)}{\text{Measurement Noise } (R)}$

* **Scenario A (Bad Sensor):** If measurement noise ($R$) is high, $K$ is small. The filter ignores the new data and
  trusts the model.
* **Scenario B (Bad Model):** If state uncertainty ($P$) is high, $K$ is large. The filter aggressively corrects the
  estimate based on the new data.

---

## 5. Calibration: Maximum Likelihood Estimation (MLE)

* **Problem:** We usually don't know the model parameters (matrices $F, H, Q, R$).
* **Solution:** We use the Kalman Filter to run the data and calculate the **Likelihood Function**. We then use an
  optimizer to find the parameters that maximize this likelihood.
* **Why it works:** The Kalman filter naturally produces the forecast errors ($e_t$) and their variances ($V_t$). Since
  they are Gaussian, the log-likelihood is just the sum of squared errors (weighted by variance).

---

## 6. Application: Vasicek Model

* **The Model:** A standard mean-reverting interest rate model ($dr_t = \kappa(\theta - r_t)dt + \sigma dW_t$).
* **Hidden State ($Z$):** The instantaneous spot rate ($r_t$). We can't see this directly.
* **Observation ($Y$):** Bond yields. We *can* see these.
* **Why Kalman?** Because the bond pricing formula in the Vasicek model is **linear** in $r_t$, it fits perfectly into
  the Kalman framework. We can use it to "back out" the invisible spot rate from the visible yield curve.