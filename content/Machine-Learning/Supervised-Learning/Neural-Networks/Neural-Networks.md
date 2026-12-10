---
title: Neural Networks
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Deep-Learning
aliases:
  - Neural Networks
  - MLP
  - Multilayer Perceptron
  - Backpropagation
lang: en
translationKey: ml-neural-networks
---

## 1. Overcoming a Single Perceptron's Linear Limit with Hidden Layers

The **perceptron** is the classical building block of neural networks: a weighted sum of inputs passed through a threshold step function (replaced in modern networks by smooth differentiable activations):

$$
y = \mathbb{I}\!\left(\sum_{i=1}^{n} w_i x_i + b > 0\right)
$$

A single perceptron easily computes `AND`, `OR`, and `NOT` (for `AND`, take $w_1 = w_2 = 1,\, b = -1.5$). Yet on the equally tiny **XOR** function—outputting $1$ when inputs differ and $0$ when they match—a single perceptron fails completely: positive corners $(0, 1), (1, 0)$ and negative corners $(0, 0), (1, 1)$ sit diagonally opposite, so no single straight line can separate them.

![[ml-perceptron-xor-en.svg]]

Inserting a single **hidden layer** breaks the deadlock. Two hidden units compute $h_1 = x_1 \lor x_2$ (`OR`) and $h_2 = \neg(x_1 \land x_2)$ (`NAND`), mapping $(0, 1)$ and $(1, 0)$ onto the exact same hidden coordinate $(1, 1)$. A final linear `AND` unit then slices the transformed space cleanly in two—capturing the defining strength of multilayer networks: **warping representation space layer by layer until tangled patterns become linearly separable**.

---

## 2. Stacking Linear Transforms and Nonlinear Activations into Feedforward Networks

Chaining affine transformations and nonlinear activations into a directed acyclic graph produces a **feedforward neural network** (Multilayer Perceptron, MLP):

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = g\!\left(z^{(l)}\right)
$$

with $a^{(0)} = x$ and $a^{(L)} = \hat{y}$. The activation $g$ must be nonlinear; without it, any stack of linear layers collapses algebraically into one single matrix multiply $W^{(L)}\cdots W^{(1)} x$.

### a. Hidden Activations and the Vanishing Gradient Problem

![[ml-activations-en.svg]]

- **Sigmoid** $\sigma(z) = \frac{1}{1 + e^{-z}}$ and **Tanh** $\tanh(z) = 2\sigma(2z) - 1$: Both flatten out for large $|z|$ (saturation regions) where derivatives approach $0$. In deep networks, multiplying many tiny derivatives during backpropagation shrinks early-layer gradients toward zero (**vanishing gradients**).
- **ReLU and variants**: $g(z) = \max(0, z)$ keeps derivative $1$ across the entire positive half-line, mitigating vanishing gradients while remaining trivial to compute. Adding a small negative slope (Leaky ReLU $\max(\alpha z, z)$ or learnable PReLU) prevents units from becoming permanently inactive on negative inputs.

### b. Task-Specific Output Heads and the Unified Negative Log-Likelihood View

The final hidden representation $h$ passes through an output unit matched to the target type:

| Task | Output Unit | Assumed Output Distribution | Resulting NLL Loss |
| :--- | :--- | :--- | :--- |
| **Regression** | Linear $\hat{y} = W^T h + b$ | Gaussian $\mathcal{N}(\hat{y}, I)$ | Mean Squared Error ($L_2$) |
| **Binary classification** | Sigmoid $\hat{y} = \sigma(w^T h + b)$ | Bernoulli | Binary Cross-Entropy |
| **Multi-class** | Softmax $\hat{y} = \mathrm{softmax}(W^T h + b)$ | Categorical | Cross-Entropy $-\sum_{c=1}^{C} y_c \log \hat{y}_c$ |

> [!eureka] Most Standard Losses Are Special Cases of Negative Log-Likelihood
> Rather than separate ad-hoc inventions, MSE, MAE, binary logistic loss, and multi-class cross-entropy (everything except [[Support-Vector-Machine|SVM]]'s Hinge Loss) are all **negative log-likelihood** $-\mathbb{E}[\log p_\theta(y \mid x)]$ under different probabilistic output assumptions—swapping Gaussian noise for a Laplace distribution in regression immediately produces the outlier-robust $L_1$ (MAE) loss.

### c. Width Guarantees Approximation While Depth Saves Parameters

- **Width (Universal Approximation Theorem)**: A single hidden layer with nonlinear activations can, given enough width, approximate any continuous function on a compact domain to arbitrary precision.
- **Depth (Representational Efficiency)**: Shallow networks often need exponentially many units to express compositional structure, whereas deeper networks reuse intermediate features across layers with far fewer parameters.

---

## 3. Computing Every Gradient Efficiently via Backpropagation

Modern networks contain millions of parameters nested inside deep compositions. Estimating derivatives one parameter at a time is intractable; **backpropagation** applies the **chain rule** to compute *every* gradient in just one forward pass plus one backward pass:

![[ml-mlp-backprop-en.svg]]

1. **Forward pass**: Compute and cache $z^{(l)}$ and $a^{(l)}$ layer by layer until evaluating the scalar loss $L(\hat{y}, y)$.
2. **Backward pass**: Define each layer's local error signal $\delta^{(l)} = \frac{\partial L}{\partial z^{(l)}}$ and propagate it backward from the output:
   - Output layer:
     $$
     \delta^{(L)} = \frac{\partial L}{\partial a^{(L)}} \odot g'\!\left(z^{(L)}\right)
     $$
   - Earlier layers:
     $$
     \delta^{(l)} = \left(W^{(l+1)T}\delta^{(l+1)}\right) \odot g'\!\left(z^{(l)}\right)
     $$
   - Parameter gradients reuse the cached forward activations directly:
     $$
     \frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} a^{(l-1)T}, \qquad
     \frac{\partial L}{\partial b^{(l)}} = \delta^{(l)}
     $$

```python title="Vanilla Implementation"
import numpy as np

def train_two_layer_mlp(
    X: np.ndarray, y: np.ndarray, hidden: int = 16, lr: float = 0.1, steps: int = 1000, seed: int = 0
):
    """Two-layer ReLU + Sigmoid MLP with explicit forward and backward passes (binary cross-entropy)."""
    rng = np.random.default_rng(seed)
    m, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    b2 = np.zeros(1)
    y_col = y.reshape(-1, 1)

    for _ in range(steps):
        # 1. Forward pass (cache z1, a1 for backward reuse)
        z1 = X @ W1 + b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ W2 + b2
        y_hat = 1.0 / (1.0 + np.exp(-np.clip(z2, -500.0, 500.0)))

        # 2. Backward pass (Sigmoid + BCE simplifies output delta to y_hat - y)
        dz2 = (y_hat - y_col) / m
        dW2, db2 = a1.T @ dz2, dz2.sum(axis=0)

        dz1 = (dz2 @ W2.T) * (z1 > 0)
        dW1, db1 = X.T @ dz1, dz1.sum(axis=0)

        # 3. Gradient descent step
        W2 -= lr * dW2; b2 -= lr * db2
        W1 -= lr * dW1; b1 -= lr * db1

    return W1, b1, W2, b2
```

---

## Appendix: Regularization and Optimizer Evolution

### a. Common Regularization Techniques

- **Weight decay ($L_2$) and sparsity ($L_1$)**: Add $\frac{\lambda}{2}\|W\|_2^2$ or $\lambda\|W\|_1$ to curb oversized weights.
- **Early stopping**: Track validation loss during training and keep the checkpoint before validation error starts rising.
- **Dropout**: Randomly zero out a fraction of hidden units on each training step so the network avoids brittle co-adaptations, behaving like an implicit ensemble of weight-sharing subnetworks.

### b. From SGD to Adam

Once gradients are known, update rules tackle two recurring optimization obstacles—**oscillation across narrow ravines** and **uneven gradient scales across dimensions**:

1. **Mini-batch SGD**: Estimate $g_t$ on a small batch and step $\theta \leftarrow \theta - \eta g_t$—fast, yet prone to zigzagging across steep valleys.
2. **Momentum (SGDM)**: Smooth gradients with an exponential moving average $v_t = \beta v_{t-1} + g_t$, then step $\theta \leftarrow \theta - \eta v_t$ so consistent directions accelerate while opposing oscillations cancel.
3. **Adaptive step sizes (AdaGrad → RMSProp)**: Accumulate squared gradients $r_t$ per coordinate and scale updates by $\frac{\eta}{\sqrt{r_t} + \delta} \odot g_t$ so rare features take larger steps and frequent ones stay controlled. **RMSProp** replaces AdaGrad's unbounded sum with a moving average $r_t = \rho r_{t-1} + (1 - \rho) g_t \odot g_t$ so learning rates never decay to zero prematurely.
4. **Adam**: Combines **first-moment momentum ($s_t$)** and **second-moment adaptive scaling ($r_t$)** with early-step bias correction, serving as the default optimizer across deep learning:
   $$
   s_t = \beta_1 s_{t-1} + (1 - \beta_1) g_t, \qquad
   r_t = \beta_2 r_{t-1} + (1 - \beta_2) g_t \odot g_t
   $$
   $$
   \hat{s}_t = \frac{s_t}{1 - \beta_1^t}, \qquad
   \hat{r}_t = \frac{r_t}{1 - \beta_2^t}, \qquad
   \theta \leftarrow \theta - \frac{\eta}{\sqrt{\hat{r}_t} + \delta} \odot \hat{s}_t
   $$
