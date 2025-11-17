## 1. The Big Picture: What & Why

* **What is a Neural Network?** It's a flexible model that learns complex patterns by stacking simple, non-linear
  transformations. Each stage (or "layer") learns increasingly abstract features from the data.
* **What is "Deep Learning"?** This is just a term for a neural network with *many* layers (i.e., it's "deep").
* **What is "Feed-Forward"?** This means information flows in only *one direction*: from input to hidden layers to the
  final output. There are no loops or backward connections.
* **Why are they so powerful? (The "Magic")** The **Universal Approximator Theorem**. This theorem states that a basic
  two-layer network (with one hidden layer) can approximate *any* continuous function, as long as the hidden layer is
  *wide* enough (i.e., has enough hidden units). This explains their incredible flexibility.

---

## 2. The Architecture: A "Forward Pass"

This is the 4-step process of how a network takes an input $X$ and produces a final prediction $\hat{f}(X)$.

1. **Input to Hidden (Linear):** The input vector $X$ (which includes a bias/intercept $X^{(0)}=1$) is multiplied by the
   first weight matrix $w^{(1)}$ to get "activations."
   > $a^{(1)} = w^{(1)}X$

2. **Apply Hidden Activation (Non-Linear):** A non-linear function $h$ (like **ReLU**) is applied element-wise to the
   activations. This "bends" the data and is the key to learning non-linear patterns.
   > $Z = h(a^{(1)})$

3. **Hidden to Output (Linear):** The resulting hidden units $Z$ (which are *also* augmented with a bias $Z_0=1$) are
   multiplied by the second weight matrix $w^{(2)}$.
   > $a^{(2)} = w^{(2)}Z$

4. **Apply Output Activation (Non-Linear):** A final activation function $g$ (like **Softmax**) is applied to get the
   final prediction $\hat{f}(X)$.
   > $\hat{f}(X) = g(a^{(2)})$

---

## 3. The "Settings": Choosing Your Activation Functions

The choices for $h$ (hidden) and $g$ (output) are critical and depend on your task.

### 🧠 Hidden Layer Function ($h$)

* **Job:** To introduce non-linearity *inside* the network.
* **Old (Avoid):** Sigmoid or Tanh. They suffer from the **vanishing gradient problem**, which stops the network from
  training.
* **Modern (Standard):** **ReLU (Rectified Linear Unit)**.
  > $h(u) = \max(0, u)$
* **Why ReLU?** It's computationally fast and **does not** have a vanishing gradient for positive values, allowing
  gradients to flow and the network to learn.

### 🎯 Output Layer Function ($g$)

* **Job:** To format the final answer for your specific problem.
* **For Regression:** Use the **Identity** function ($g(x) = x$). The final output is just the raw activation $a^{(2)}$.
* **For Classification:** Use the **Softmax** function. This takes the vector of raw activations $a^{(2)}$ and squashes
  them into a valid probability distribution (all outputs are between 0 and 1, and they all sum to 1).

---

## 4. The Training Process: How a Network Learns

This is a three-part process: defining a goal (loss), choosing an algorithm (SGD), and using an engine (
backpropagation).

### Part 1: The Goal (Objective/Loss Function)

You must first define what a "good" or "bad" prediction is. We do this by defining a **loss function** $O(w)$ that we
want to *minimize*.

* **For Regression:** **Sum of Squared Errors (SSE)**. (Minimize the squared difference between $\hat{f}(x_i)$
  and $y_i$).
* **For Classification:** **Cross-Entropy** (also called Negative Log-Likelihood). (Minimize the negative
  log-probability of the *correct* class).

### Part 2: The Algorithm (GD vs. SGD)

How do we find the weights $w$ that minimize the loss? We use gradient descent.

* **Standard Gradient Descent (GD):**
    * **How:** Computes the gradient $\nabla O$ using the *entire dataset* at every step.
    * **Problems:** 1. **Extremely slow** on large datasets. 2. Gets **stuck** in the first "local minimum" it finds.

* **Stochastic Gradient Descent (SGD):**
    * **How:** Approximates the gradient using only a small, random **"mini-batch"** of samples (e.g., 32 or 64) at each
      step.
    * **Advantages:**
        1. **Fast:** The update is vastly faster than full GD.
        2. **Better:** The "noisy" gradient helps the algorithm "bounce out" of bad local minima, often leading to a
           better final solution.

### Part 3: The Engine (Backpropagation)

How does SGD get the gradient $\nabla O$ it needs for the update?

* **Backpropagation:** This is the *algorithm* that efficiently computes the gradient for all parameters.
* **How it works:** It is just a clever and recursive application of the **chain rule**.
* **The Full Loop:** At each training step:
    1. **Forward Pass:** Run a mini-batch of data *forward* through the network to get the prediction.
    2. **Backward Pass:** Run the error *backward* (using the chain rule) to calculate the gradient of the loss with
       respect to every single weight.
    3. **Parameter Update:** Use the calculated gradient in the SGD update rule to "nudge" all the weights in the
       correct direction:
       > $w^{(t+1)} = w^{(t)} - \eta\nabla O^{(k)}$
    