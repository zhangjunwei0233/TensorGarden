---
title: Support Vector Machine (SVM)
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Linear-Models
aliases:
  - SVM
  - Support Vector Machine
  - Kernel Trick
lang: en
translationKey: ml-svm
---

## 1. Finding the Widest Separating Corridor Between Classes

### a. Maximum-Margin Intuition and Support Vectors

When binary data (labeled $y \in \{-1, +1\}$) is linearly separable, infinitely many hyperplanes $w^T x + b = 0$ classify every training point correctly. A boundary grazing right past the edge of one class is fragile: even small noise at test time can push new points across the line.

The **Support Vector Machine (SVM)** selects the unique hyperplane that maximizes the empty corridor separating the two classes. Half of that corridor width is the **margin** $m$, and the few critical points resting directly on the corridor edges are the **support vectors**.

![[ml-svm-margin-en.svg]]

### b. Translating Maximum Margin into a Convex Quadratic Program

Rescaling $(w, b)$ by any positive constant leaves the hyperplane unchanged. To remove that redundancy, we fix the scale so that the closest positive and negative points satisfy $w^T x^{(+)} + b = +1$ and $w^T x^{(-)} + b = -1$ (the **canonical hyperplane**).

The total corridor width $2m$ is then the projection of $x^{(+)} - x^{(-)}$ onto the unit normal $\frac{w}{\|w\|}$:

$$
2m = \left(\frac{w}{\|w\|}\right)^T\big(x^{(+)} - x^{(-)}\big) = \frac{1 - (-1)}{\|w\|} = \frac{2}{\|w\|}
$$

Maximizing $\frac{2}{\|w\|}$ is equivalent to minimizing $\frac{1}{2}\|w\|^2$, giving the **hard-margin SVM** convex quadratic program:

$$
\min_{w, b}\ \frac{1}{2}\|w\|^2 \qquad \text{s.t.}\quad y^{(i)}\big(w^T x^{(i)} + b\big) \ge 1,\quad i = 1, \dots, n
$$

## 2. Allowing Noisy Margin Violations with Soft-Margin Slack

Hard-margin SVM demands that *every single* training point lie outside the corridor. A handful of mislabeled outliers can make the problem infeasible—or force a severely pinched boundary that overfits.

To handle realistic noisy data, **soft-margin SVM** introduces a nonnegative **slack variable** $\xi_i \ge 0$ for each example (red point above), permitting violations at a controlled penalty:

$$
\min_{w, b, \xi}\ \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i \qquad
\text{s.t.}\quad y^{(i)}\big(w^T x^{(i)} + b\big) \ge 1 - \xi_i,\quad \xi_i \ge 0
$$

- $\xi_i = 0$: cleanly outside the margin corridor;
- $0 < \xi_i < 1$: correctly classified, yet inside the margin with low confidence;
- $\xi_i > 1$: crosses the decision hyperplane (misclassified).

The hyperparameter $C > 0$ balances corridor width against tolerance for violations: larger $C$ penalizes violations strictly (approaching hard margin), while smaller $C$ prefers a wider, smoother boundary.

> [!eureka] Geometric Max-Margin Meets Empirical Risk Minimization
> From the soft-margin constraints, the optimal slack is $\xi_i = \max\big(0,\, 1 - y^{(i)}(w^T x^{(i)} + b)\big)$—the **Hinge Loss**. Substituting it back (with $\lambda = \frac{1}{2C}$) puts SVM side by side with [[Logistic-Regression|logistic regression]]:
> - **SVM**: $\displaystyle \sum_{i=1}^n \max\big(0,\, 1 - y^{(i)}(w^T x^{(i)} + b)\big) + \lambda\|w\|^2$
> - **Logistic regression**: $\displaystyle \sum_{i=1}^n \log\!\Big(1 + e^{-y^{(i)}(w^T x^{(i)} + b)}\Big) + \lambda\|w\|^2$
>
> Both share the exact "data loss + L2 penalty" ERM structure. The crucial difference is that Hinge Loss assigns **exact zero loss and zero gradient** to every point safely past the margin ($y_i(w^T x_i + b) \ge 1$), which is why only support vectors govern the SVM boundary.

```python title="Vanilla Implementation"
import numpy as np

def fit_linear_svm(
    X: np.ndarray, y: np.ndarray, C: float = 1.0, lr: float = 0.01, steps: int = 1000
) -> tuple[np.ndarray, float]:
    """Subgradient descent for soft-margin linear SVM (Hinge Loss + L2, labels y in {-1, +1})."""
    m, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        margins = y * (X @ w + b)
        violated = margins < 1.0  # Only support vectors & margin violations contribute gradients
        grad_w = w - C * (X[violated].T @ y[violated]) / m
        grad_b = -C * float(np.sum(y[violated])) / m
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b
```

---

## 3. Handling Nonlinear Boundaries via the Kernel Trick

Many datasets cannot be split by a straight line in raw input space (such as concentric rings). Mapping inputs through a nonlinear transformation $\phi(x)$ into a higher-dimensional space can untangle the classes so a linear hyperplane separates them cleanly.

![[ml-svm-kernel-trick-en.svg]]

Computing $\phi(x)$ explicitly can become astronomically expensive—or impossible when the target space is infinite-dimensional. Turning to the SVM **dual formulation** (derived in the appendix) reveals a decisive shortcut: throughout both training and prediction, mapped points $\phi(x)$ **only ever appear inside pairwise inner products $\phi(x^{(i)})^T \phi(x^{(j)})$**.

We therefore never need to evaluate $\phi(x)$ at all—we simply evaluate a **kernel function** $K(x, x') = \phi(x)^T \phi(x')$ directly in the original input space. That is the **kernel trick**.

| Common Kernel | Formula $K(x, x')$ | Intuition & Typical Use |
| :--- | :--- | :--- |
| **Linear** | $x^T x'$ | Standard linear SVM; strong default for high-dimensional sparse data (e.g., text) |
| **Polynomial** | $(x^T x' + c)^p$ | Implicitly includes all feature interactions up to degree $p$ |
| **Gaussian (RBF)** | $\exp\!\left(-\gamma\|x - x'\|^2\right)$ | Corresponds to an **infinite-dimensional** space measuring local similarity; versatile nonlinear default |

> [!note]- Which functions qualify as valid kernels? (Mercer's Theorem)
> A symmetric function $K(x, x')$ represents an inner product in some feature space if and only if, for every finite sample set $\{x^{(1)}, \dots, x^{(n)}\}$, the Gram matrix $K_{ij} = K(x^{(i)}, x^{(j)})$ is **positive semidefinite**.

---

## Appendix: Lagrange Duality and the Origin of Support Vectors

Two claims above—that only a handful of support vectors determine the boundary, and that kernels work because only pairwise inner products appear—emerge naturally once we pass to the dual problem. For hard-margin SVM, introduce Lagrange multipliers $\alpha_i \ge 0$:

$$
L(w, b, \alpha) = \frac{1}{2}\|w\|^2 + \sum_{i=1}^{n}\alpha_i\Big[1 - y^{(i)}\big(w^T x^{(i)} + b\big)\Big]
$$

Because the primal is a convex quadratic program satisfying Slater's condition, **strong duality** lets us swap $\min_{w, b}\max_{\alpha \ge 0} L$ into $\max_{\alpha \ge 0}\min_{w, b} L$.

1. **Minimize over $(w, b)$**: Setting partial derivatives to zero gives
   $$
   w = \sum_{i=1}^{n}\alpha_i y^{(i)} x^{(i)}, \qquad \sum_{i=1}^{n}\alpha_i y^{(i)} = 0
   $$
2. **Substitute back to obtain the dual QP** (solved efficiently in practice by **SMO**, updating pairs of multipliers analytically):
   $$
   \max_{\alpha \ge 0}\ \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y^{(i)} y^{(j)}\,\big(x^{(i)}\big)^T x^{(j)}
   \qquad \text{s.t.}\quad \sum_{i=1}^{n}\alpha_i y^{(i)} = 0
   $$
   Soft-margin SVM simply caps the multipliers at $0 \le \alpha_i \le C$; kernel SVM replaces $(x^{(i)})^T x^{(j)}$ directly with $K(x^{(i)}, x^{(j)})$.
3. **KKT complementary slackness explains sparsity**: At optimality,
   $$
   \alpha_i\Big[1 - y^{(i)}\big(w^T x^{(i)} + b\big)\Big] = 0
   $$
   - Every point strictly past the margin ($y^{(i)}(w^T x^{(i)} + b) > 1$) must have $\alpha_i = 0$—removing it leaves the hyperplane completely unchanged.
   - Only points with $\alpha_i > 0$ sit on the boundary $y^{(i)}(w^T x^{(i)} + b) = 1$: the **support vectors** $\mathcal{SV}$. Prediction reduces to a weighted sum over support vectors alone:
   $$
   f(x) = \sum_{i \in \mathcal{SV}} \alpha_i y^{(i)} K\big(x^{(i)}, x\big) + b
   $$
   where $b$ is recovered from the support vectors (averaged over $\mathcal{SV}$ for numerical stability).
