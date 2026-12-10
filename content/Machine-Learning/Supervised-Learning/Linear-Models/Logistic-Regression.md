---
title: Logistic Regression
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Linear-Models
aliases:
  - Logistic Regression
  - Softmax Regression
lang: en
translationKey: ml-logistic-regression
---

## 1. Why Linear Regression Fails on Discrete Classification

In binary classification, labels take discrete values $y \in \{0, 1\}$ (for instance, spam vs. legitimate email). Applying [[Linear-Regression|linear regression]] $z = w^T x + b$ directly to $0/1$ targets runs into two immediate flaws:

1. **Unbounded outputs**: Linear scores span $(-\infty, +\infty)$, which cannot be read as probabilities and allow extreme, already-correct examples to tilt the entire decision line.
2. **Misaligned penalties**: Under squared error, a confidently correct example ($y = 1$ with $z = 10$) suffers a huge penalty that pushes the boundary in the wrong direction.

To fix both issues, we keep the clean linear score $z = w^T x + b$ and pass it through a smooth monotone squashing function that maps any real number into $(0, 1)$, yielding a valid probability.

## 2. Mapping Scores with Sigmoid and Optimizing Binary Cross-Entropy

### a. Turning Linear Scores into a Probability Boundary

That squashing function is the **Sigmoid** (logistic) function:

$$
h_\theta(x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = w^T x + b
$$

![[ml-logistic-sigmoid-multiclass-en.svg]]

- $h_\theta(x)$ models the conditional probability $P(y = 1 \mid x; \theta)$.
- Scores $z > 0$ map to $\sigma(z) > 0.5$ (predict $1$); scores $z < 0$ map to $\sigma(z) < 0.5$ (predict $0$).
- The hyperplane $w^T x + b = 0$ forms a linear **decision boundary** splitting feature space into two half-spaces.

### b. Cross-Entropy Loss and Gradients from Maximum Likelihood

Plugging $\sigma(w^T x + b)$ into MSE produces a **non-convex** surface full of flat regions where gradients stall precisely when predictions are most wrong.

Modeling each binary label as a Bernoulli draw $P(y \mid x) = \hat{p}^y (1 - \hat{p})^{1-y}$ (with $\hat{p} = h_\theta(x)$) and maximizing training likelihood leads directly to minimizing **negative log-likelihood**—the **binary cross-entropy (log) loss**:

$$
J(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)}\log h_\theta(x^{(i)}) + \big(1 - y^{(i)}\big)\log\big(1 - h_\theta(x^{(i)})\big)\Big]
$$

This objective is strictly **convex** and behaves intuitively: when $y = 1$ and $\hat{p} \to 0$, the loss $-\log(\hat{p}) \to +\infty$ and delivers the strongest corrective gradient.

Differentiating $J(\theta)$ reveals a remarkable cancellation—the Sigmoid derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ cancels the denominator of the logarithm:

$$
\nabla_w J = \frac{1}{m} X^T\big(h_\theta(X) - y\big), \qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\big(h_\theta(x^{(i)}) - y^{(i)}\big)
$$

The gradient matches linear regression in form, differing only in how $h_\theta$ is defined. Because no closed-form solution exists, parameters are fit with gradient descent or quasi-Newton solvers (such as L-BFGS), typically paired with L2 or L1 regularization so weights do not diverge on linearly separable data.

```python title="Vanilla Implementation"
import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))

def fit_logistic_regression(
    X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000, l2: float = 0.0
) -> tuple[np.ndarray, float]:
    """Batch gradient descent for binary logistic regression with optional L2 penalty."""
    m, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        err = p - y
        w -= lr * ((X.T @ err) / m + (l2 / m) * w)
        b -= lr * float(np.mean(err))
    return w, b
```

> [!eureka] Why Is a Classifier Called Logistic "Regression"?
> Inverting $p = \sigma(w^T x + b)$ yields $\ln\frac{p}{1 - p} = w^T x + b$. The left-hand side is the **log-odds (logit)**, a continuous quantity spanning $(-\infty, +\infty)$. Logistic regression is literally performing linear regression on the log-odds, then reading back class probabilities.

---

## 3. Extending Binary Classification to Multiple Classes

When labels span $K$ classes ($y \in \{1, \dots, K\}$), two natural extensions apply:

### a. Reduction to Binary Classifiers (OvR and OvO)

- **One-vs-Rest (OvR)**: Train $K$ binary classifiers, each separating class $k$ from all others, and predict the class with the highest score. Simple, though each sub-problem faces class imbalance.
- **One-vs-One (OvO)**: Train one binary classifier for every pair of classes ($\binom{K}{2}$ models total) and predict by majority vote. Balanced per pair, at the cost of quadratic model count.

### b. Direct Multi-Class Modeling via Softmax Regression

The direct approach—and standard output head across deep learning—assigns each class its own weight vector to compute a length-$K$ logit vector $z = Wx + b$, then normalizes it into a probability distribution via **Softmax** (right side of the figure above):

$$
P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

Maximum likelihood again yields **multi-class cross-entropy loss**:

$$
\ell_{\text{CE}}(x, y; W, b) = -\sum_{k=1}^{K}\mathbb{I}_{[y=k]}\log P(y = k \mid x) = -\log\frac{e^{z_y}}{\sum_{j=1}^{K} e^{z_j}}
$$

For $K = 2$, Softmax regression reduces algebraically to binary Sigmoid logistic regression.

---

## 4. Handling Class Imbalance and the Margin Limitation

- **Class imbalance**: When one class vastly outnumbers the other, a default $0.5$ cutoff biases predictions toward the majority class. Common fixes include tuning the decision threshold using [[Foundations-of-Supervised-Learning#4. Choosing Evaluation Metrics Matched to the Task|PR / ROC curves]], re-weighting the loss by class frequency, or resampling (oversampling via SMOTE / undersampling).
- **No explicit preference for wide margins**: On linearly separable data, infinitely many hyperplanes achieve zero training error. Which boundary generalizes most reliably when new test points arrive with slight noise? Seeking the widest safety corridor between classes leads directly to the [[Support-Vector-Machine|Support Vector Machine (SVM)]].
