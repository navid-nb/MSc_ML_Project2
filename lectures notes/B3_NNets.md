# Neural Networks - Lecture Notes

**Author:** Frédéric Godin
**Date:** February 24, 2025

---

## 1. Chapter Objectives

This lecture introduces the foundational concepts of neural
networks. We will cover two main topics:

1. **Feed-forward neural networks:** What they are,
   how they are structured, and why they are so powerful.
2. **Estimation procedures:** The algorithms we use to
   *train* these networks to make accurate predictions.

This chapter is based on parts of Chapter 5 of Bishop (2006).

---

## 2. Overview of Neural Networks

### 2.1 What are Neural Networks? 🧠

Neural networks are a class of highly flexible models used for
prediction. They work by stacking multiple, simple, non-linear
transformations of the input data to learn complex patterns.

Think of them as a system that learns in stages. Each stage (or
"layer") takes the output of the previous one and learns an
increasingly abstract feature.

We will focus on a specific, common class called
**feed-forward neural networks**, also known as
**multilayer perceptrons (MLPs)**.

---

### 2.2 Applications and Success Stories

Neural networks have become state-of-the-art in pattern
recognition across many domains:

- Digit recognition (e.g., reading zip codes)
- Playing complex games (e.g., Chess, Go)
- Vocal recognition (e.g., smart assistants)
- Image recognition (e.g., tagging photos)
- Natural language processing (e.g., translation, chatbots)

---

### 2.3 Deep Learning

You will often hear the term **"deep learning"**. This simply
refers to training a neural network with a *large* number
of layers (hence, "deep").

- **Multiple layers:** Each layer learns a different
  representation of the data.
- **Sequential feature learning:** The first layer might learn
  simple edges, the next layer shapes, the next layer objects,
  and so on.

---

## 3. Notation (Model Setup)

Before we build a network, we need to define our notation for
the data.

- **Predictors (Inputs):** We denote predictors as a column
  vector $X$. We *always* add a constant $X^{(0)} = 1$ to
  act as the **bias** (or intercept term), just like in
  linear regression.
  $$X = \begin{bmatrix} X^{(0)} \\ X^{(1)} \\ \vdots \\ X^{(p)} \end{bmatrix} = \begin{bmatrix} 1 \\ X^{(1)} \\ \vdots \\ X^{(p)} \end{bmatrix}$$

- **Responses (Outputs):** We consider $K$-dimensional
  responses, $Y$.
  $$Y = \begin{bmatrix} Y^{(1)} \\ \vdots \\ Y^{(K)} \end{bmatrix}$$

- **Classification Responses:** For classification, we use
  **one-hot encoding**. If an observation belongs to class $k$
  (out of $K$ total classes), its response vector $Y$ is
  all zeros, except for a $1$ in the $k$-th position.
  $$Y = [0, \ldots, 0, 1, 0, \ldots, 0]^T$$

---

## 4. Two-Layer Feed-Forward Neural Network

Let's build the simplest useful network: a two-layer network.
It has an **input layer**, one **hidden layer**, and an
**output layer**.

We choose $M$ as the number of "neurons" (or units) in our
hidden layer.

### 4.1 Parameter Matrices

The network is defined by two matrices of parameters (weights)
that we need to learn.

**First layer (Input $\to$ Hidden):** An $M \times (p+1)$ matrix.
$$w^{(1)} = \begin{bmatrix} w^{(1)}_{1,0} & \cdots & w^{(1)}_{1,p} \\ \vdots & \ddots & \vdots \\ w^{(1)}_{M,0} & \cdots & w^{(1)}_{M,p} \end{bmatrix}$$

**Second layer (Hidden $\to$ Output):** A $K \times (M+1)$ matrix.
$$w^{(2)} = \begin{bmatrix} w^{(2)}_{1,0} & \cdots & w^{(2)}_{1,M} \\ \vdots & \ddots & \vdots \\ w^{(2)}_{K,0} & \cdots & w^{(2)}_{K,M} \end{bmatrix}$$

---

### 4.2 The Network "Forward Pass" (Making a Prediction)

A "forward pass" is the process of taking an input $X$ and
following the steps through the network to get a final prediction
$\hat{f}(X)$.

#### Step 1: Input to Hidden Layer (Linear + Non-linear)

First, we do a linear transformation (a matrix multiplication)
of the inputs $X$ using the first-layer weights $w^{(1)}$.
This gives a vector of "activations" $a^{(1)}$.

$$a^{(1)} := w^{(1)}X = \begin{bmatrix} \sum_{j=0}^p w^{(1)}_{1,j} X^{(j)} \\ \vdots \\ \sum_{j=0}^p w^{(1)}_{M,j} X^{(j)} \end{bmatrix}$$

Second, we apply a **non-linear activation function** $h$
to *each element* of $a^{(1)}$. This "squashes" the
activations and introduces non-linearity. The result is
the vector $Z^*$, representing the hidden layer's output.

$$Z^*_m = h(a^{(1)}_m), \quad m = 1, \ldots, M$$

#### Step 2: Augment Hidden Layer with Bias

Just as we did for the input layer, we add a constant bias
term ($Z_0 = 1$) to the hidden layer's output. This will
act as the intercept for the *next* layer.

$$Z := \begin{bmatrix} Z_0 \\ Z^*_1 \\ \vdots \\ Z^*_M \end{bmatrix} = \begin{bmatrix} 1 \\ h(a^{(1)}_1) \\ \vdots \\ h(a^{(1)}_M) \end{bmatrix}$$

These elements $Z$ are called the **hidden units**.

#### Step 3: Hidden Layer to Output Layer (Linear)

We repeat the linear transformation, this time multiplying
the hidden units $Z$ by the second-layer weights $w^{(2)}$.
This gives the final "output activations" $a^{(2)}$.

$$a^{(2)} := w^{(2)}Z = \begin{bmatrix} \sum_{m=0}^M w^{(2)}_{1,m} Z_m \\ \vdots \\ \sum_{m=0}^M w^{(2)}_{K,m} Z_m \end{bmatrix}$$

#### Step 4: Final Prediction (Non-linear)

Finally, we apply a second (and often different)
**output activation function** $g$ to the output
activations $a^{(2)}$ to get our final prediction $\hat{f}(X)$.

$$\hat{f}(X) := [\hat{f}^{(1)}(X) \cdots \hat{f}^{(K)}(X)]^T = g(a^{(2)})$$

---

### 4.3 Compact Network Representation

The entire process can be summarized in one (nested) formula:

$$\hat{f}(X) = g\left( w^{(2)} \cdot \begin{bmatrix} 1 \\ h(w^{(1)}X) \end{bmatrix} \right)$$

Or, written out for a single output $k$:

$$a^{(2)}_k = w^{(2)}_{k,0} + \sum_{m=1}^M w^{(2)}_{k,m} \underbrace{h\left(w^{(1)}_{m,0} + \sum_{j=1}^p w^{(1)}_{m,j} X^{(j)}\right)}_{\text{hidden unit } Z_m}$$

The final prediction is $\hat{f}(X) = g(a^{(2)})$.

---

## 5. Activation Functions (The $h$ function)

The choice of the non-linear function $h$ is critical. Its
job is to "bend" the data, allowing the network to
learn complex patterns that a simple linear model cannot.

### 5.1 Historical Activation Functions

- **Logistic Sigmoid:** $h(u) = \frac{1}{1 + e^{-u}}$
    - Squashes values to be between $(0, 1)$.
    - Suffers from the **vanishing gradient problem**
      (gradients go to zero for large inputs),
      which makes training slow or impossible.

- **Hyperbolic Tangent (tanh):** $h(u) = \frac{e^{u} - e^{-u}}{e^{u} + e^{-u}}$
    - Squashes values to be between $(-1, 1)$.
    - Is zero-centered, which is often better than sigmoid.
    - Also suffers from the vanishing gradient problem.

---

### 5.2 Modern Activation Function: ReLU

Today, the default choice is almost always the
**Rectified Linear Unit (ReLU)**.

$$h(u) = \max(0, u)$$

**Why ReLU is the standard:**

- **Computationally efficient:** It's just a $\max$ operation.
- **No vanishing gradient (for u > 0):** The gradient
  is a constant 1, which allows gradients to flow
  deep into the network.
- **Sparsity:** It outputs 0 for all negative inputs,
  which can make the network more efficient.

---

## 6. Output Activation Functions (The $g$ function)

The choice of the *final* activation function $g$ is
determined by the type of problem you are solving.

### 6.1 Regression Problems

For regression (where $Y$ is a continuous value), we
simply use the **identity function**. The output is
the activation itself.

$$g(x) = x \implies \hat{f}(X) = a^{(2)}$$

---

### 6.2 Classification Problems

For classification, we want our outputs to be
probabilities (i.e., be between 0 and 1, and
sum to 1).

We use the **softmax function** for this:

$$\hat{f}^{(k)}(X) = \frac{\exp(a^{(2)}_k)}{\sum_{\ell=1}^K \exp(a^{(2)}_\ell)}$$

This function takes the vector of output activations
$a^{(2)}$ and converts it into a valid probability
distribution across the $K$ classes.

---

## 7. Biases versus Weights

You will often hear these two terms:

- **Biases:** The parameters associated with the constant
  $1$ we added to each layer. These are the intercept terms.
    - $w^{(1)}_{m,0}$ (first layer biases)
    - $w^{(2)}_{k,0}$ (second layer biases)

- **Weights:** All other parameters, which multiply the
  actual data or hidden units.
    - $w^{(1)}_{m,j}$ for $j > 0$
    - $w^{(2)}_{k,m}$ for $m > 0$

---

## 8. Multi-Layer Neural Networks (Deep Learning)

We've only built a two-layer network, but the true
power comes from stacking many layers.

- **Why "Feed-Forward"?** The model is called
  feed-forward because information flows in
  only one direction: from input $\to$ hidden $\to$ output.
  There are no loops or backward connections.

- **Adding More Layers:** We can easily generalize
  this structure. Instead of sending the second
  layer's output $a^{(2)}$ to the $g$ function,
  we can treat it as *input* for a *third* layer:
    1. Apply $h$ to $a^{(2)}$ to get $z^{(2)}$.
    2. Add a bias $Z_0 = 1$.
    3. Define a new weight matrix $w^{(3)}$.
    4. Calculate $a^{(3)} = w^{(3)}z^{(2)}$.
    5. The final prediction is $\hat{f}(X) = g(a^{(3)})$.

- **General $L$-Layer Network:** We can repeat this
  process $L$ times.
  $$X \xrightarrow{w^{(1)}} a^{(1)} \xrightarrow{h} z^{(1)} \xrightarrow{w^{(2)}} a^{(2)} \cdots \xrightarrow{w^{(L)}} a^{(L)} \xrightarrow{g} \hat{f}(X)$$

---

## 9. Universal Approximator Property 💡

This is the "magic" property that explains *why*
neural networks are so powerful.

**Theorem:** A two-layer network with a linear
output ($g=$ identity) and a non-linear $h$ can
uniformly approximate *any* continuous function on
a compact input domain to *any* arbitrary accuracy,
**provided the network has a sufficiently large
number of hidden units ($M$)**.

**Implications:**

- This means a neural network, if wide enough, can
  learn *any* function.
- This explains the flexibility and power of
  these models.

---

## 10. Parameter Estimation (Training)

We have the architecture. Now, how do we find the
best values for the millions of parameters in
$w^{(1)}, \ldots, w^{(L)}$? This process is
called **training**.

We will use an optimization algorithm called
**gradient descent**. This requires an
**objective function** (or "loss function") to
minimize, and an efficient way to compute
gradients, called **backpropagation**.

---

## 11. Objective Functions

To "train" the network, we must first define what
"good" and "bad" predictions are. We do this with an
objective function $O$ (or "loss function")
that we will try to minimize.

### 11.1 Regression Setting: Least Squares

For regression, we use the **sum of squared errors (SSE)**.
We want to find the weights $w$ that minimize the
squared difference between our prediction $\hat{f}(x_i)$
and the true value $y_i$.

$$\min_{w} O(w) \quad \text{where} \quad O(w) := \sum_{i=1}^n ||y_i - \hat{f}(x_i, w)||^2$$

This is a **Maximum Likelihood Estimate (MLE)** if we
assume the errors are Gaussian.

---

### 11.2 Classification Setting: Cross-Entropy

For classification, we use the **negative
log-likelihood** (also called **cross-entropy**).

Recall that our softmax output $\hat{f}^{(k)}(x_i)$ is
the network's predicted *probability* of being in
class $k$. We want to find the weights $w$ that
**maximize the probability (likelihood) of the
correct class** for all observations.

Maximizing likelihood is the same as
*minimizing the negative log-likelihood*:

$$\min_{w} O(w) \quad \text{where} \quad O(w) := \sum_{i=1}^n -\log \hat{f}^{(y_i)}(x_i; w)$$

where $y_i$ is the *true* class for observation $i$.

---

## 12. Gradient Descent (GD) 📉

This is the workhorse algorithm for finding the
parameters $\beta$ (a single giant vector of all
weights $w$) that minimize our objective $O(\beta)$.

The idea is to start with random parameters and
iteratively "nudge" them in the direction that
reduces the loss the most.

### 12.1 The Update Rule

We create a sequence of parameters $\beta^{(0)}, \beta^{(1)}, \ldots$
where $\beta^{(0)}$ is a random starting point.

$$\beta^{(t+1)} = \beta^{(t)} - \eta\nabla O(\beta^{(t)})$$

- $\eta$ is the **learning rate**, a small constant
  that controls the step size.
- $\nabla O(\beta^{(t)})$ is the **gradient** of the
  loss function. It's a vector that points in
  the direction of *steepest ascent* (where the
  loss *increases* the most).
- By *subtracting* the gradient, we move in the
  direction of **steepest descent**.

### 12.2 The Challenge: Non-Convexity

The objective function $O$ for a neural network is
**highly non-convex**. This means it's a very
bumpy landscape with many "valleys" (local minima).

- Gradient descent is guaranteed to find *a*
  minimum, but not necessarily the *global* minimum.
- To solve this, we run the algorithm multiple
  times with different random starting
  values ($\beta^{(0)}$) and pick the best result.

---

## 13. Stochastic Gradient Descent (SGD)

Gradient Descent (GD) has two major problems:

1. It gets stuck in the first local minimum it finds.
2. It's *slow*. To calculate the full gradient
   $\nabla O(\beta^{(t)})$, you have to sum the
   gradients for *every single observation* ($n$)
   in your dataset at *every single step*.
   $$\nabla O(\beta) = \sum_{i=1}^n \nabla O^{(i)}(\beta)$$

**Stochastic Gradient Descent (SGD)** solves both.

### 13.1 The SGD Update Rule

Instead of using all $n$ observations, SGD
approximates the gradient using **only one
observation** at a time (or a small "mini-batch").

$$\beta^{(t+1)} = \beta^{(t)} - \eta\nabla O^{(k)}(\beta^{(t)})$$

Here, $k$ is the index of a randomly chosen
observation (or mini-batch) at step $t$.

### 13.2 Advantages of SGD

- **Fast:** The parameter update is $n$ times
  faster. This is essential for "big data".
- **Escapes Local Minima:** The gradient from a
  single sample is "noisy." This noise helps
  the algorithm "bounce out" of sharp local
  minima and find better, flatter ones,
  leading to better generalization.

### 13.3 Mini-Batch Gradient Descent

In practice, we rarely use a single observation ($k=1$)
or the full dataset ($k=n$). We use a **mini-batch**,
where $k$ is a small subset of observations (e.g.,
$k=32$ or $k=64$).

This gives a good balance: a more stable gradient
than $k=1$, but much faster than $k=n$.

---

## 14. Backpropagation Algorithm

There is one crucial missing piece. Both GD and SGD
need the gradient $\nabla O$.

For a network with millions of parameters,
calculating the derivative of $O$ with respect to
every single weight $w^{(J)}_{j,k}$ seems like an
impossible task.

The **backpropagation algorithm** is a clever and
efficient algorithm that makes this possible. It
uses the chain rule recursively to compute all
gradients in just two passes (one forward, one backward).

### 14.1 The Core Idea

Backpropagation works by starting at the end of the
network (the loss) and moving backward, layer by
layer, propagating the error.

We want to find $\frac{\partial O^{(i)}}{\partial w^{(J)}_{j,k}}$
(the gradient of the loss for one sample $i$ with
respect to one weight).

It can be shown that this derivative is:

$$\frac{\partial O^{(i)}}{\partial w^{(J)}_{j,k}} = (\text{Error Signal}) \times (\text{Input Signal})$$

More formally, we can define a variable $U^{(s)}_k$
as the error at layer $s$:
$U^{(s)}_k := \frac{\partial a^{(L)}}{\partial a^{(s)}_k}$
(how much the final activation $a^{(L)}$ changes if
we "wiggle" the activation $a^{(s)}_k$).

### 14.2 The Backpropagation Recursion

Backpropagation gives us a simple recursive formula
to find these $U$ error terms, moving *backward*
from the last layer ($s=L$) to the first ($s=1$).

**1. Initialization (at the last layer, $s=L$):**
The error is simply 1 (assuming a 1D output).
$$U^{(L)}_\ell = 1$$

**2. Recursion (for $s = L-1, \ldots, 1$):**
The error at a layer $s$ is the *sum* of the
errors from the *next* layer ($s+1$), weighted
by the connections $w^{(s+1)}$ and the local
gradient $h'$.

$$U^{(s)}_k = h'(a^{(s)}_k) \sum_{\ell} U^{(s+1)}_\ell w^{(s+1)}_{\ell,k}$$

### 14.3 The Full Algorithm

To train a neural network at each step:

1. **Forward Pass:** Take an input $X$ (or a
   mini-batch) and run it *forward* through
   the network to compute all activations
   $a^{(1)}, \ldots, a^{(L)}$ and the final
   prediction $\hat{f}(X)$.
2. **Backward Pass:** Use the backpropagation
   recursion (Sec 14.2) to compute all the
   error terms $U^{(L)}, \ldots, U^{(1)}$
   *backward* from the output.
3. **Gradient Calculation:** Use the $a$
   (from forward pass) and $U$ (from
   backward pass) terms to easily compute
   the full gradient $\nabla O^{(i)}$ for
   all weights.
4. **Parameter Update:** Use the gradient
   from step 3 in the SGD update rule
   (Sec 13.1) to update the weights $\beta$.

Repeat for many "epochs" (passes over the data).

---

## 15. Key Takeaways

- **Flexible:** Neural networks are "universal
  approximators" that can learn highly
  complex, non-linear patterns.
- **Architecture:** They are built by stacking
  layers. A "feed-forward" network passes
  information in one direction (input $\to$ output).
- **Activations:** Non-linear functions like
  **ReLU** ($h = \max(0, u)$) are the key
  to the network's power.
- **Output Function:** The final layer $g$
  depends on the task: **Identity** for
  regression, **Softmax** for classification.
- **Training:** We minimize a **loss function**
  (Squared Error for regression, Cross-Entropy
  for classification).
- **Optimization:** We use **Stochastic Gradient
  Descent (SGD)** (with mini-batches)
  because it's fast and helps escape local minima.
- **Gradients:** The **Backpropagation** algorithm
  is the efficient engine that uses the chain
  rule to calculate the gradients needed for SGD.

---

**End of Lecture Notes**