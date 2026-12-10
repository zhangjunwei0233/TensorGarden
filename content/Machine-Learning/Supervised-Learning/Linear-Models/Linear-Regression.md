---
title: Linear Regression
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Linear-Models
aliases:
  - Linear Regression
  - Polynomial Regression
  - Ridge Regression
  - Lasso
lang: en
translationKey: ml-linear-regression
---

## 1. Fitting Continuous Targets with Linear Combinations and MSE

Given continuous features $x = (x_1, \dots, x_d)^T$, regression predicts a real-valued target $y$ (such as estimating a home's price from area, location, and age). The simplest model expresses the prediction as a weighted sum of features plus a bias term:

$$
\hat{y} = h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d = \theta^T x
$$

Prepending a constant $1$ to every feature vector ($x = [1, x_1, \dots, x_d]^T$) folds the bias $\theta_0$ cleanly into the inner product. For $d = 1$ this describes a line; for $d > 1$, a hyperplane. Stacking all $m$ examples as rows of $X \in \mathbb{R}^{m \times (d+1)}$ writes every prediction at once as $\hat{y} = X\theta$.

To choose the best parameters $\theta$, we minimize the **Mean Squared Error (MSE)**—the average squared vertical residual $e_i = \hat{y}^{(i)} - y^{(i)}$:

$$
J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}\big(h_\theta(x^{(i)}) - y^{(i)}\big)^2 = \frac{1}{2m}\|X\theta - y\|_2^2
$$

The factor $\frac{1}{2}$ leaves the minimizer untouched and cancels cleanly with the exponent $2$ during differentiation.

## 2. Solving the Global Optimum via Normal Equation or Gradient Descent

The MSE objective $J(\theta)$ is a convex quadratic bowl with a single global minimum and no local traps. Two complementary methods find it:

![[ml-linreg-geometry-en.svg]]

### a. The Normal Equation as an Orthogonal Projection

Setting the gradient directly to zero yields a closed-form solution:

$$
\nabla_\theta J(\theta) = \frac{1}{m}X^T(X\theta - y) = 0 \implies \theta^* = (X^T X)^{-1} X^T y
$$

> [!eureka] The Geometry Behind the Normal Equation
> Treat each column of $X$ as a vector in $\mathbb{R}^m$. All reachable linear predictions $X\theta$ span a subspace $\mathrm{Col}(X)$. The point in that subspace closest in Euclidean distance to the target vector $y$ is its **orthogonal projection**—meaning the residual $e = y - X\theta^*$ must be perpendicular to every column of $X$: $X^T(y - X\theta^*) = 0$. The Normal Equation is simply that geometric fact written in matrix algebra.

If features are collinear or $d > m$, $X^T X$ is singular and cannot be inverted; removing redundant features, computing the pseudoinverse via SVD, or adding L2 regularization resolves this directly.

### b. Iterative Gradient Descent for Large-Scale Problems

Inverting a $(d+1)\times(d+1)$ matrix costs roughly $O(d^3)$, which becomes prohibitive when $d$ reaches the tens of thousands. **Gradient descent** avoids matrix inversion altogether by stepping repeatedly opposite the gradient with step size (learning rate) $\alpha$:

$$
\theta \leftarrow \theta - \frac{\alpha}{m} X^T(X\theta - y)
$$

Each iteration costs $O(md)$ and scales smoothly to huge datasets and mini-batch stochastic updates.

```python title="Vanilla Implementation"
import numpy as np

def fit_normal_equation(X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
    """Closed-form linear / Ridge regression (bias column added automatically, unpenalized)."""
    Xb = np.c_[np.ones(len(X)), X]
    reg = l2 * np.eye(Xb.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.pinv(Xb.T @ Xb + reg) @ (Xb.T @ y)

def fit_gradient_descent(
    X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 1000, l2: float = 0.0
) -> np.ndarray:
    """Batch gradient descent for linear regression."""
    Xb = np.c_[np.ones(len(X)), X]
    m, d = Xb.shape
    theta = np.zeros(d)
    for _ in range(steps):
        grad = (Xb.T @ (Xb @ theta - y)) / m
        grad[1:] += (l2 / m) * theta[1:]
        theta -= lr * grad
    return theta
```

---

## 3. Extending to Nonlinear Curves via Polynomial Feature Maps

Linear regression sounds restricted to straight lines, yet the word "linear" refers to linearity **in the parameters $\theta$**, not in the raw input $x$.

By pre-computing nonlinear basis functions $\phi(x)$—most commonly powers and pairwise interactions such as $[1, x, x^2, x^3]$ or $x_1 x_2$—fitting a curve reduces straight back to multivariable linear regression:

$$
h_\theta(x) = \theta_0 + \theta_1 x + \theta_2 x^2 + \dots + \theta_p x^p = \theta^T \phi(x)
$$

This **explicit feature map** dramatically expands expressiveness, while introducing two practical hazards:
1. **Severe scale mismatch**: If $x \in [1, 1000]$, then $x^3$ reaches $10^9$, stretching loss contours into narrow valleys that stall gradient descent.
2. **High-degree overfitting**: Larger degrees $p$ allow the curve to oscillate wildly just to pass through noisy training points.

> [!eureka] A Bridge from Polynomial Features to the Kernel Trick
> Polynomial regression lifts low-dimensional inputs explicitly into a higher-dimensional feature space before running a linear model. When $d$ is large, forming every high-degree interaction explicitly triggers a combinatorial explosion; in [[Support-Vector-Machine|SVM]], the **kernel trick** achieves the same effect without ever constructing $\phi(x)$ explicitly.

---

## 4. Taming Overfitting with L2 (Ridge) and L1 (Lasso) Regularization

A hallmark of polynomial overfitting is wildly inflated weights of opposite signs canceling one another to twist the curve. Adding a penalty on weight magnitude (leaving the bias $\theta_0$ unpenalized) reins those oscillations in:

- **L2 Regularization (Ridge)**: Penalizes squared weight magnitudes:
  $$
  J_{\text{Ridge}}(\theta) = \frac{1}{2m}\|X\theta - y\|_2^2 + \frac{\lambda}{2m}\sum_{j=1}^{d}\theta_j^2
  $$
  Besides shrinking weights smoothly, its closed form $(X^T X + \lambda I')^{-1}X^T y$ adds positive values along the diagonal, guaranteeing invertibility.
- **L1 Regularization (Lasso)**: Penalizes absolute weight magnitudes:
  $$
  J_{\text{Lasso}}(\theta) = \frac{1}{2m}\|X\theta - y\|_2^2 + \frac{\lambda}{m}\sum_{j=1}^{d}|\theta_j|
  $$

On paper, Ridge and Lasso differ only by a square versus an absolute value, yet their solutions behave strikingly differently: Ridge shrinks weights smoothly without setting them to zero, whereas Lasso drives irrelevant feature weights to **exact zero**, performing automatic feature selection.

Where does that difference come from? Rewriting the penalized objective as minimizing MSE inside a norm budget $\|\theta\|_p \le t$ makes the geometry unmistakable:

![[ml-regularization-l1-l2-en.svg]]

The L2 budget is a smooth circle (hypersphere), so expanding MSE ellipses almost always kiss it at an off-axis point where all coordinates remain nonzero. The L1 budget is a diamond (cross-polytope) whose sharp corners lie directly on the coordinate axes—making an expanding ellipse far more likely to strike a corner first, snapping the corresponding weight $\theta_j$ to zero.

> [!eureka] Regularization as Maximum A Posteriori (MAP) Estimation
> Viewing MSE as Maximum Likelihood Estimation under Gaussian output noise, adding an L2 penalty corresponds to placing a zero-mean **Gaussian prior** on the weights, while L1 corresponds to a **Laplace prior** (sharply peaked at zero, expressing a belief that most weights vanish). Larger $\lambda$ places greater trust in that prior relative to noisy finite data.

---

## Appendix: Feature Scaling and Hyperparameter Selection

1. **Feature scaling**: Before running gradient descent or regularization, put features on comparable scales—typically via **standardization** $x_j \leftarrow (x_j - \mu_j)/\sigma_j$ (zero mean, unit variance) or min-max normalization to $[0, 1]$. Always compute $\mu_j, \sigma_j$ **solely on the training split** and reuse them on validation/test data to prevent leakage.
2. **Learning rate and model tuning**: Scan learning rates on a log grid ($10^{-3}, 3\times 10^{-3}, 10^{-2}, \dots$) while inspecting the loss curve; choose polynomial degree $p$ and regularization strength $\lambda$ via [[Foundations-of-Supervised-Learning#3. Selecting Generalizing Models with Held-Out Validation Data|K-fold cross-validation]].
