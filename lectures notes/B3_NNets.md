# Neural Networks - Lecture Notes

**Author:** Frédéric Godin  
**Date:** February 24, 2025

---

## 1. Chapter Objectives

The purpose of this lecture is to introduce:

1. **Feed-forward neural networks**
2. **Estimation procedures** for neural network parameters

This chapter presents parts of Chapter 5 of Bishop (2006).

---

## 2. Overview of Neural Networks

### 2.1 What are Neural Networks?

Neural networks are very flexible prediction models which rely on combining non-linear transformations of predictors to make predictions.

We will study a specific class of neural networks called **feed-forward neural networks** or **multilayer perceptrons**.

---

### 2.2 Applications and Success Stories

Neural network models have been successfully implemented for pattern recognition in many domains:

- Digit recognition
- Playing chess/go
- Vocal recognition
- Image recognition
- Natural language processing

---

### 2.3 Deep Learning

**Deep learning** involves training a neural network with a large number of layers to sequentially learn several features of a given object.

**Key characteristics:**

- Multiple layers (hence "deep")
- Sequential feature learning
- Each layer learns increasingly abstract representations

---

## 3. Feed-Forward Neural Network Structure

### 3.1 Notation for Predictors

Predictors are denoted as a column vector:

$$X = \begin{bmatrix} X^{(0)} \\ X^{(1)} \\ \vdots \\ X^{(p)} \end{bmatrix}$$

where $X^{(0)} = 1$ for all observations $i = 1, \ldots, n$ (intercept/bias term).

---

### 3.2 Notation for Responses

We consider $K$-dimensional responses:

$$Y = \begin{bmatrix} Y^{(1)} \\ \vdots \\ Y^{(K)} \end{bmatrix}$$

---

### 3.3 Classification Response Notation

For classification, the response $Y$ of an observation in class $k$ is denoted by:

$$Y = [0, \ldots, 0, 1, 0, \ldots, 0]^T$$

where the $1$ appears in the $k$-th element.

This means:
- $Y^{(k)} = 1$
- $Y^{(j)} = 0$ for $j \neq k$

$K$ is the number of possible classes.

---

## 4. Two-Layer Feed-Forward Neural Network

### 4.1 Parameter Matrices

We introduce two parameter matrices ($M$ is a given integer):

**First layer parameters** - An $M$ by $(p+1)$ matrix:

$$w^{(1)} = \begin{bmatrix} w^{(1)}_{1,0} & \cdots & w^{(1)}_{1,p} \\ \vdots & \ddots & \vdots \\ w^{(1)}_{M,0} & \cdots & w^{(1)}_{M,p} \end{bmatrix}$$

**Second layer parameters** - A $K$ by $(M+1)$ matrix:

$$w^{(2)} = \begin{bmatrix} w^{(2)}_{1,0} & \cdots & w^{(2)}_{1,M} \\ \vdots & \ddots & \vdots \\ w^{(2)}_{K,0} & \cdots & w^{(2)}_{K,M} \end{bmatrix}$$

---

### 4.2 Network Forward Pass

#### 4.2.1 Step 1: First Linear Transformation

The first layer parameters perform a linear transformation:

$$a^{(1)} := w^{(1)}X$$

Which gives:

$$a^{(1)} = \begin{bmatrix} a^{(1)}_1 \\ \vdots \\ a^{(1)}_M \end{bmatrix} = \begin{bmatrix} \sum_{j=0}^p w^{(1)}_{1,j} X^{(j)} \\ \vdots \\ \sum_{j=0}^p w^{(1)}_{M,j} X^{(j)} \end{bmatrix}$$

Elements of vector $a^{(1)}$ are known as **activations**.

---

#### 4.2.2 Step 2: Apply Non-linear Activation Function

A suitable non-linear transform $h : \mathbb{R} \to \mathbb{R}$ is applied to all transformed predictors:

$$Z^*_m = h(a^{(1)}_m), \quad m = 1, \ldots, M$$

This defines the vector:

$$Z^* = \begin{bmatrix} Z^*_1 \\ \vdots \\ Z^*_M \end{bmatrix}$$

$h$ is known as an **activation function** or **transfer function**.

---

#### 4.2.3 Step 3: Augment with Bias

The $Z^*$ vector is augmented to include a constant predictor $Z_0 := 1$:

$$Z := \begin{bmatrix} Z_0 \\ Z_1 \\ \vdots \\ Z_M \end{bmatrix} = \begin{bmatrix} 1 \\ Z^*_1 \\ \vdots \\ Z^*_M \end{bmatrix} = \begin{bmatrix} 1 \\ h(a^{(1)}_1) \\ \vdots \\ h(a^{(1)}_M) \end{bmatrix}$$

Elements of vector $Z$ are referred to as **hidden units** of the neural network.

---

#### 4.2.4 Step 4: Second Linear Transformation

A second linear transform is applied to the hidden units:

$$a^{(2)} := w^{(2)}Z$$

Which gives:

$$a^{(2)} = \begin{bmatrix} a^{(2)}_1 \\ \vdots \\ a^{(2)}_K \end{bmatrix} = \begin{bmatrix} \sum_{m=0}^M w^{(2)}_{1,m} Z_m \\ \vdots \\ \sum_{m=0}^M w^{(2)}_{K,m} Z_m \end{bmatrix}$$

Elements of vector $a^{(2)}$ are known as **output unit activations**.

---

#### 4.2.5 Step 5: Final Prediction

The prediction vector for the $K$-dimensional response is:

$$\hat{f}(X) := [\hat{f}^{(1)}(X) \cdots \hat{f}^{(K)}(X)]^T = g(a^{(2)})$$

where $g$ is another activation function (the **output activation function**).

---

### 4.3 Compact Network Representation

The neural network prediction can be written more compactly as:

$$g(a^{(2)}_1, \ldots, a^{(2)}_K)$$

where:

$$a^{(2)}_k = w^{(2)}_{k,0} + \sum_{m=1}^M w^{(2)}_{k,m} \underbrace{h\left(w^{(1)}_{m,0} + \sum_{j=1}^p w^{(1)}_{m,j} X^{(j)}\right)}_{\text{hidden unit } Z_m}$$

---

## 5. Activation Functions

### 5.1 Historical Activation Functions

Typical functions $h$ that were used historically:

**Logistic sigmoid:**

$$h(u) = \frac{1}{1 + e^{-u}}$$

- **Range:** $(0, 1)$
- Smooth, differentiable
- Suffers from vanishing gradient problem

**Hyperbolic tangent:**

$$h(u) = \frac{e^{u} - e^{-u}}{e^{u} + e^{-u}}$$

- **Range:** $(-1, 1)$
- Zero-centered
- Also suffers from vanishing gradient

---

### 5.2 Modern Activation Functions

**Rectified Linear Unit (ReLU):**

$$h(u) = \max(0, u)$$

Recent deep learning references (Goodfellow et al., 2016, p.168) suggest using ReLU because:

- Computationally efficient
- Reduces vanishing gradient problem
- Sparse activation (many zeros)
- Better gradient flow in deep networks

---

## 6. Output Activation Functions

### 6.1 Regression Problems

For regression problems, $g$ is the **identity function**:

$$g(x) = x$$

$$\hat{f}(X) = a^{(2)}$$

---

### 6.2 Classification Problems

For classification problems, the response for a class-$k$ observation is:

$$Y = [0 \cdots 0 \quad 1 \quad 0 \cdots 0]^T$$

where the $1$ appears in the $k$-th element.

Then $g$ is typically the **softmax function**:

$$\hat{f}^{(k)}(X) = \frac{\exp(a^{(2)}_k)}{\sum_{\ell=1}^K \exp(a^{(2)}_\ell)}$$

**Properties:**

- $\hat{f}^{(k)}(X) \in (0, 1)$ for all $k$
- $\sum_k \hat{f}^{(k)}(X) = 1$
- Gives a "probability" that the response is from class $k$

**Log-softmax (useful for computation):**

$$\log \hat{f}^{(k)}(X) = a^{(2)}_k - \log\left(\sum_{j=1}^K \exp(a^{(2)}_j)\right)$$

---

## 7. Graphical Representation

The neural network can be represented as a directed graph:

- **Input layer:** Original features $X^{(0)}, X^{(1)}, \ldots, X^{(p)}$
- **Hidden layer:** Hidden units $Z_1, \ldots, Z_M$
- **Output layer:** Outputs $y_1, \ldots, y_K$
- **Connections:** Represented by weights $w^{(1)}$ and $w^{(2)}$

**Key feature:** Information flows in one direction (feed-forward) from input → hidden → output.

---

## 8. Biases versus Weights

### 8.1 Biases

Parameters associated with the constant predictor $1$:

- $w^{(1)}_{m,0}$ (first layer biases)
- $w^{(2)}_{k,0}$ (second layer biases)

### 8.2 Weights

Other parameters:

- $w^{(1)}_{m,j}$ for $j \neq 0$ (first layer weights)
- $w^{(2)}_{k,m}$ for $m \neq 0$ (second layer weights)

---

## 9. Multi-Layer Neural Networks

### 9.1 Why Feed-Forward?

The neural network model is called **feed-forward** because:

1. To perform a prediction, one starts with inputs $X$
2. Then "goes forward" through the network
3. By sequentially applying transformations: $w^{(1)}$, $h$, $w^{(2)}$, $g$

---

### 9.2 Two-Layer Structure

The presented network is a **two-layer network**:

- **First layer:** Transform $w^{(1)}$ coupled with activation function $h$
- **Second layer:** Transform $w^{(2)}$ coupled with activation function $g$

---

### 9.3 Adding Additional Layers

The two-layer structure can be generalized to incorporate additional layers.

**Example - Three-layer network:**

Instead of $g(a^{(2)})$ as predictions, create a second hidden layer:

$$z^{(2)} = [1, h(a^{(2)})]^T$$

$$a^{(3)} = w^{(3)}z^{(2)}$$

$$\hat{f}(X) = g(a^{(3)})$$

---

### 9.4 General $L$-Layer Network

A feed-forward neural network with $L$ layers involves:

$$X \xrightarrow{w^{(1)}} a^{(1)} \xrightarrow{h} z^{(1)} \xrightarrow{w^{(2)}} a^{(2)} \xrightarrow{h} z^{(2)} \cdots \xrightarrow{w^{(L)}} a^{(L)} \xrightarrow{g} \hat{f}(X)$$

An arbitrary number of additional layers can be included.

---

### 9.5 Sparse Networks

**Modifications for improved performance:**

In some instances, some weights $w^\ell_{i,j}$ are constrained to be zero to obtain a **sparse network**.

- Not all units are connected to each other
- Reduces number of parameters
- Can improve generalization

---

## 10. Universal Approximator Property

### 10.1 Main Result

Feed-forward neural networks are said to be **universal approximators**.

**Theorem:** A two-layer network with linear outputs ($g =$ identity) can uniformly approximate any continuous function on a compact input domain to arbitrary accuracy, provided the network has a sufficiently large number of hidden units.

---

### 10.2 Implications

- Neural networks can approximate any function from a very large class of functions
- This result holds for a wide range of hidden unit activation functions
- The key is having enough hidden units ($M$ sufficiently large)
- Explains the flexibility and power of neural networks

---

## 11. Parameter Estimation Overview

### 11.1 The Problem

Now that the neural network model structure is defined, the remaining task is to obtain suitable parameter estimates:

- Estimates for $w^{(1)}, \ldots, w^{(L)}$

### 11.2 Methods

We will discuss:

1. Gradient descent methods
2. Stochastic gradient descent
3. Backpropagation algorithm

---

## 12. Objective Functions

### 12.1 Regression Setting: Least Squares

In a regression setting, the usual objective function is the **sum of squared prediction errors**:

$$\min_{w^{(1)}, \ldots, w^{(L)}} O(w^{(1)}, \ldots, w^{(L)})$$

where:

$$O(w^{(1)}, \ldots, w^{(L)}) := \sum_{i=1}^n ||y_i - \hat{f}(x_i, w^{(1)}, \ldots, w^{(L)})||^2$$

**Note:** Least squares estimates are equivalent to maximum likelihood estimates if responses are Gaussian centered on $f(x_i)$ with constant variance.

---

### 12.2 Classification Setting: Maximum Likelihood

In a classification setting, the objective function is typically the **negative log-likelihood**:

$$O(w^{(1)}, \ldots, w^{(L)}) := \sum_{i=1}^n -\log \hat{f}^{(y_i)}(x_i; w^{(1)}, \ldots, w^{(L)})$$

where:

- $y_i$ is the class of observation $i$
- $\hat{f}^{(y_i)}$ is the probability assigned to class $y_i$ (the $y_i$-th element of vector $\hat{f}(x_i)$)

**Note:** Recall that the vector $\hat{f}(X)$ contains estimated probabilities of being in each respective class.

---

### 12.3 Vectorial Notation for Classification

One can write:

$$\log \hat{f}^{(y_i)}(x_i; w^{(1)}, \ldots, w^{(L)}) = y_i \bullet \log \hat{f}(x_i; w^{(1)}, \ldots, w^{(L)})$$

where $\bullet$ denotes the scalar product.

This is consistent with the vectorial notation of $y_i$ (a vector of zeros except for element $k$ which is one when the observation is from class $k$).

---

### 12.4 Softmax in Classification

The softmax function is used to assign probabilities:

$$\hat{f}^{(k)}(X; w^{(1)}, \ldots, w^{(L)}) = \frac{\exp(a^{(L)}_k)}{\sum_{j=1}^K \exp(a^{(L)}_j)}$$

The log-softmax can be used to express log-probabilities:

$$\log \hat{f}^{(k)}(X; w^{(1)}, \ldots, w^{(L)}) = a^{(L)}_k - \log\left(\sum_{j=1}^K \exp(a^{(L)}_j)\right)$$

---

## 13. Gradient Descent

### 13.1 Parameter Vector

Define the set of all network parameters stacked into a vector $\beta$:

$$\beta := \text{vec}(w^{(1)}, \ldots, w^{(L)})$$

This is a single vector containing all network parameters.

---

### 13.2 Sequential Refinement

The objective is to produce a sequence of parameter sets:

$$\beta^{(0)}, \beta^{(1)}, \beta^{(2)}, \ldots$$

for which the objective function $O$ will be decreasing.

---

### 13.3 Gradient Descent Update Rule

The sequence is determined by:

$$\beta^{(t+1)} = \beta^{(t)} - \eta\nabla O(\beta^{(t)})$$

where:

- $\eta$ is the **learning rate** (constant that characterizes the speed at which parameters move to reach the optimum)
  - The value of $\eta$ is decided before running the algorithm
  - Sometimes $\eta$ can vary at each iteration (use $\eta^{(t)}$ at iteration $t$)

- $\nabla O(\beta^{(t)})$ is the gradient of $O$ with respect to $\beta$ evaluated at $\beta^{(t)}$

---

### 13.4 Interpretation

Incrementing the current value of parameters by $-\eta\nabla O(\beta^{(t)})$ entails:

- Moving the parameter values in the direction where the objective function decreases the most
- This is the **steepest descent direction**

---

### 13.5 Convergence Properties

**Convergence:**

- As the sequence $\{\beta^{(t)}\}$ approaches a critical point
- The gradient will converge to zero
- The sequence will converge

**Important caveat:**

- The sequence might not necessarily converge to a global minimum
- A local minimum or saddle point can be reached

---

### 13.6 Multiple Starting Values

**Strategy:**

- Reaching the global minimum might not be necessary (a local minimum could exhibit sufficient performance)
- The gradient descent algorithm should be applied with different starting values $\beta^{(0)}$
- Different starting values might lead to different terminal values (different local optima)
- Generate many values for $\beta^{(0)}$ randomly
- Compare quality of fit at various local optima to determine the most suitable one

---

### 13.7 Challenge: Non-Convexity

The inability of gradient descent to escape local minima can be problematic for neural networks.

**Why?**

- The objective function $O$ associated with a neural network is notoriously **highly non-convex**
- Due to the non-linear transforms embedded through activation functions
- The function $O$ therefore typically possesses a large amount of local optima that are not global optima

---

## 14. Stochastic Gradient Descent (SGD)

### 14.1 Motivation

An approach called **stochastic gradient descent** was developed to:

1. Allow the parameter optimization to escape local minima
2. Handle very large datasets

---

### 14.2 Decomposition of Objective Function

Often, the objective function can be decomposed as a sum over all observations:

$$\nabla O(\beta^{(t)}) = \sum_{i=1}^n \nabla O^{(i)}(\beta^{(t)})$$

from some $O^{(i)}(\beta^{(t)})$ which depends only on observation $i$ and parameters $\beta^{(t)}$.

---

### 14.3 Decomposition for Different Settings

**For least squares in regression:**

$$O^{(i)}(\beta) = ||y_i - \hat{f}(x_i, \beta)||^2$$

**For maximum likelihood in classification:**

$$O^{(i)}(\beta) = -\log \hat{f}^{(y_i)}(x_i; \beta) = -y_i \bullet \log \hat{f}(x_i; \beta)$$

---

### 14.4 Gradient Decomposition

The gradient can be decomposed as:

$$\nabla O(\beta^{(t)}) = \frac{\partial O}{\partial \beta}(\beta^{(t)}) = \nabla\sum_{i=1}^n O^{(i)}(\beta^{(t)}) = \sum_{i=1}^n \nabla O^{(i)}(\beta^{(t)})$$

---

### 14.5 Gradient for Least Squares

For the least squares regression setting:

$$\begin{align}
\nabla O^{(i)}(\beta^{(t)}) &= \frac{\partial}{\partial \beta} ||y_i - \hat{f}(x_i, \beta)||^2\Big|_{\beta=\beta^{(t)}} \\
&= \frac{\partial}{\partial \beta} \sum_{k=1}^K (y_i^{(k)} - \hat{f}^{(k)}(x_i, \beta))^2\Big|_{\beta=\beta^{(t)}} \\
&= -\sum_{k=1}^K 2(y_i^{(k)} - \hat{f}^{(k)}(x_i, \beta)) \frac{\partial}{\partial \beta} \hat{f}^{(k)}(x_i, \beta)\Big|_{\beta=\beta^{(t)}}
\end{align}$$

---

### 14.6 Gradient for Classification

For the maximum likelihood classification setting:

$$\nabla O^{(i)}(\beta^{(t)}) = \frac{\partial}{\partial \beta} \left(-\log \hat{f}^{(y_i)}(x_i; \beta)\right)\Big|_{\beta=\beta^{(t)}} = -\frac{1}{\hat{f}^{(y_i)}(x_i; \beta)} \times \frac{\partial}{\partial \beta} \hat{f}^{(y_i)}(x_i; \beta)\Big|_{\beta=\beta^{(t)}}$$

---

### 14.7 SGD Update Rule

The stochastic gradient approach involves using a **single observation** to update the parameters on each iteration:

$$\beta^{(t+1)} = \beta^{(t)} - \eta\nabla O^{(k)}(\beta^{(t)})$$

where:

$$k = \begin{cases} t \bmod n & \text{if } t \bmod n < n \\ n & \text{if } t \bmod n = 0 \end{cases}$$

In other words: Cycle through observations $1, 2, \ldots, n, 1, 2, \ldots$

---

### 14.8 Advantages of SGD

**Escaping local minima:**

- Using one observation at a time to update parameters means we most likely have:
  $$\nabla O^{(k)}(\beta^{(t)}) \neq 0$$
  at critical points
- Therefore the optimization can escape local minima

**Computational efficiency:**

- Another advantage: allows updating parameters without having to go through all observations
- If $n$ is very large, passing through all observations might be time-consuming
- This can lead to faster convergence

---

### 14.9 Mini-Batch Gradient Descent

An extension called **"batch"** gradient involves considering a subset of observations instead of a single one:

$$\beta^{(t+1)} = \beta^{(t)} - \eta\nabla\sum_{k\in K^{(t)}} O^{(k)}(\beta^{(t)})$$

where $K^{(t)} \subseteq \{1, \ldots, n\}$.

**Benefits:**

- Balance between full gradient descent and SGD
- Can leverage vectorized computations
- More stable gradient estimates than single-sample SGD

---

## 15. Backpropagation Algorithm

### 15.1 The Challenge

The optimization of neural network parameters (through gradient descent or stochastic gradient descent) requires the computation of the gradient:

$$\nabla O^{(i)}(\beta^{(t)}), \quad i = 1, \ldots, n$$

The **backpropagation algorithm** provides a simple approach to computing such derivatives.

---

### 15.2 Setup (Regression Case)

Without loss of generality, we introduce the backpropagation algorithm for:

- The regression case with least squares objective function
- One-dimensional outputs

**Note:** Steps to derive the classification case with maximum likelihood, or with multi-dimensional outputs, are analogous.

**Simplification:** Since the neural network output (and thus the last layer activation) is in one dimension:

- We can denote $a^{(L)} = a^{(L)}$ (scalar)
- We consider identity final activation function: $g(x) = x$

---

### 15.3 Starting Point

Let $J \in \{1, \ldots, L\}$.

Then:

$$\frac{\partial O^{(i)}}{\partial w^{(J)}_{j,k}} = -2(y_i - \hat{f}(x_i, w^{(1)}, \ldots, w^{(L)})) \times \underbrace{g'(a^{(L)})}_{=1} \times \frac{\partial a^{(L)}}{\partial w^{(J)}_{j,k}}$$

The backpropagation offers a convenient recursive formula to compute:

$$\frac{\partial a^{(L)}}{\partial w^{(J)}_{j,k}}$$

---

### 15.4 Notation

Define $Z^{(0)}_\ell = X^{(\ell)}$.

Recall that:

$$a^{(J)}_m = w^{(J)}_{m,0} + \sum_{\ell=1}^{\#(J-1)} w^{(J)}_{m,\ell} Z^{(J-1)}_\ell$$

where $\#J$ is the number of activations in the level-$J$ layer.

---

### 15.5 First Decomposition

Thus:

$$\begin{align}
\frac{\partial a^{(L)}}{\partial w^{(J)}_{j,k}} &= \sum_{m=1}^{\#J} \left(\frac{\partial a^{(L)}}{\partial a^{(J)}_m}\right) \times \left(\frac{\partial a^{(J)}_m}{\partial w^{(J)}_{j,k}}\right) \\
&= \sum_{m=1}^{\#J} \left(\frac{\partial a^{(L)}}{\partial a^{(J)}_m}\right) \times \mathbb{1}_{\{j=m\}} \times \left(\frac{\partial a^{(J)}_m}{\partial w^{(J)}_{j,k}}\right) \\
&= \left(\frac{\partial a^{(L)}}{\partial a^{(J)}_j}\right) \times \left(\frac{\partial a^{(J)}_j}{\partial w^{(J)}_{j,k}}\right)
\end{align}$$

---

### 15.6 Computing $\frac{\partial a^{(J)}_j}{\partial w^{(J)}_{j,k}}$

Again, since:

$$a^{(J)}_j = w^{(J)}_{j,0} + \sum_{\ell=1}^{\#(J-1)} w^{(J)}_{j,\ell} Z^{(J-1)}_\ell$$

we have:

$$\frac{\partial a^{(J)}_j}{\partial w^{(J)}_{j,k}} = Z^{(J-1)}_k = \begin{cases} X^{(k)} & \text{if } J = 1 \\ 1 & \text{if } J > 1, k = 0 \\ h(a^{(J-1)}_k) & \text{if } J > 1, k > 0 \end{cases}$$

where $Z^{(J-1)}_k$ is the hidden unit $k$ from the $(J-1)$-th hidden layer.

---

### 15.7 Recursive Relationship

For $t \geq 1$ and any $m, k$ (Recall $\#J$ is the number of activations in level-$t$ layer):

$$a^{(t+1)}_m = w^{(t+1)}_{m,0} + \sum_{i=1}^{\#t} w^{(t+1)}_{m,i} h(a^{(t)}_i)$$

Therefore:

$$\frac{\partial a^{(t+1)}_m}{\partial a^{(t)}_k} = w^{(t+1)}_{m,k} h'(a^{(t)}_k)$$

---

### 15.8 Defining $U$ Variables

For $s = 1, \ldots, L$, define:

$$U^{(s)}_k := \frac{\partial a^{(L)}}{\partial a^{(s)}_k} = \begin{cases} \mathbb{1}_{\{k=1\}} & \text{for } s = L \\ \sum_{\ell} \left(\frac{\partial a^{(L)}}{\partial a^{(s+1)}_\ell}\right)\left(\frac{\partial a^{(s+1)}_\ell}{\partial a^{(s)}_k}\right) & \text{for } s = 1, \ldots, L-1 \end{cases}$$

Thus:

$$\frac{\partial a^{(L)}}{\partial a^{(J)}_j} = U^{(J)}_j$$

---

### 15.9 Backpropagation Recursion

The following recursive formula allows computing the $U$'s:

$$\begin{align}
U^{(s)}_k &= \sum_{\ell} \left(\frac{\partial a^{(L)}}{\partial a^{(s+1)}_\ell}\right)\left(\frac{\partial a^{(s+1)}_\ell}{\partial a^{(s)}_k}\right) \\
&= \sum_{\ell} U^{(s+1)}_\ell w^{(s+1)}_{\ell,k} h'(a^{(s)}_k) \\
&= h'(a^{(s)}_k) \sum_{\ell} U^{(s+1)}_\ell w^{(s+1)}_{\ell,k}
\end{align}$$

where the recursion is initialized with:

$$U^{(L)}_\ell = \mathbb{1}_{\{\ell=1\}} = 1$$

---

### 15.10 Why "Backpropagation"?

The algorithm is called **backpropagation** because it involves:

1. Sequentially computing $U^{(L)}, U^{(L-1)}, \ldots, U^{(1)}$
2. Going backward through the network
3. From the output layer to the input layer

---

### 15.11 Summary

Previous formulas were all we needed to compute the gradient:

$$\nabla O^{(i)}(\beta^{(t)})$$

**Algorithm:**

1. **Forward pass:** Compute all activations $a^{(1)}, a^{(2)}, \ldots, a^{(L)}$
2. **Backward pass:** Compute $U^{(L)}, U^{(L-1)}, \ldots, U^{(1)}$ using recursion
3. **Gradient:** Combine results to get $\frac{\partial O^{(i)}}{\partial w^{(J)}_{j,k}}$ for all parameters

---

## 16. Key Takeaways

### 16.1 Neural Network Characteristics

- **Flexibility:** Neural networks are very flexible prediction models
- **Non-linearity:** Rely on non-linear transformations through activation functions
- **Layered structure:** Information flows through multiple layers
- **Universal approximation:** Can approximate any continuous function with enough hidden units

---

### 16.2 Architecture

- **Feed-forward:** Information flows in one direction (input → output)
- **Hidden units:** Intermediate representations learned from data
- **Activation functions:** Introduce non-linearity (ReLU is modern standard)
- **Output layer:** Different activation functions for different tasks (identity for regression, softmax for classification)

---

### 16.3 Training

**Objective functions:**
- **Regression:** Sum of squared errors (least squares)
- **Classification:** Negative log-likelihood (cross-entropy)

**Optimization methods:**
- **Gradient descent:** Uses full dataset, can get stuck in local minima
- **Stochastic gradient descent:** Uses single/batch observations, can escape local minima, faster for large datasets

**Backpropagation:** Efficient algorithm to compute gradients using chain rule and dynamic programming

---

### 16.4 Practical Considerations

- **Multiple initializations:** Try different starting values due to non-convex optimization
- **Learning rate:** Critical hyperparameter controlling convergence speed
- **Network depth:** More layers allow more complex representations
- **Network width:** More hidden units increase approximation capacity

---

**End of Lecture Notes**
