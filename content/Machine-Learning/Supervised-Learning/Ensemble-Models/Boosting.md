---
title: Boosting
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Ensemble-Models
aliases:
  - Boosting
  - AdaBoost
  - GBDT
lang: en
translationKey: ml-boosting
---

## 1. Driving Ensemble Error Arbitrarily Low from Weak Learners

Training a single highly accurate classifier can be difficult, whereas finding a simple rule that barely beats random guessing (such as a one-split decision stump) is easy. In learning theory, these correspond to **strong** and **weak** learnability—and a landmark result proves them equivalent.

Suppose $T$ independent binary learners $h_t$ each achieve error rate $\epsilon < 0.5$. Combining them by majority vote produces an ensemble $H$ whose error decays exponentially in $T$ (by Hoeffding's inequality):

$$
P\big(H(x) \neq f(x)\big)
= \sum_{k=0}^{\lfloor T/2 \rfloor} \binom{T}{k}(1 - \epsilon)^k \epsilon^{T - k}
\le \exp\!\left(-\frac{1}{2}T(1 - 2\epsilon)^2\right)
$$

Even a tiny edge over chance ($1 - 2\epsilon > 0$) compounds into arbitrarily high accuracy as $T$ grows.

## 2. Sequentially Focusing on Hard Examples to Reduce Bias

That bound assumes independent learners, yet fitting the same simple model repeatedly on unchanged data just repeats the same mistakes on the same hard points.

**Boosting** breaks that repetition through **sequential training**: after round $t$ finishes, it deliberately amplifies the mistakes made so far, forcing round $t + 1$ to concentrate on those unresolved examples. Each round's weak learner then enters the final ensemble weighted by how accurately it performed:

$$
H(x) = \mathrm{sign}\!\left(\sum_{t=1}^{T}\alpha_t h_t(x)\right)
$$

> [!eureka] The Complementary Division of Labor: Bagging vs. Boosting
> Mapped onto [[Foundations-of-Supervised-Learning#2. Decomposing Excess Risk into Bias, Variance, and Optimization Error|excess risk decomposition]], the two ensemble families attack opposite error terms:
> - **[[Bagging]]** (parallel & equal-weight): pairs with **high-variance, low-bias** models (deep trees) to crush **variance**;
> - **Boosting** (sequential & weighted): pairs with **high-bias, low-variance** models (stumps or shallow trees) to crush **bias**.

---

## 3. Deriving AdaBoost Weights from Exponential Loss

**AdaBoost** (Adaptive Boosting, for labels $y \in \{-1, +1\}$) looks at first like a bundle of clever heuristics—how to score errors, how to weight learner $h_t$ by $\alpha_t$, and how to update sample weights $D_{t+1}$. Remarkably, every single rule drops out directly from minimizing one smooth **exponential loss**:

$$
L_{\text{exp}}(H) = \mathbb{E}_{(x, y)}\!\left[e^{-y H(x)}\right]
$$

![[ml-adaboost-loop-en.svg]]

### a. Bayes Optimality of Exponential Loss

Setting the derivative of the conditional expected exponential loss with respect to $H(x)$ to zero yields:

$$
\frac{\partial}{\partial H(x)}\Big[e^{-H(x)} P(y = 1 \mid x) + e^{H(x)} P(y = -1 \mid x)\Big] = 0
\implies H^*(x) = \frac{1}{2}\ln\frac{P(y = 1 \mid x)}{P(y = -1 \mid x)}
$$

Hence $\mathrm{sign}(H^*(x)) = +1$ exactly when $P(y = 1 \mid x) > P(y = -1 \mid x)$, matching the Bayes-optimal decision rule.

### b. Choosing Learner Weight from Weighted Error Rate

At round $t$, let $\epsilon_t = P_{x \sim D_t}(h_t(x) \neq y)$ be the weighted error rate of $h_t$. Minimizing the round's exponential loss

$$
L_{\text{exp}}(\alpha_t h_t \mid D_t) = e^{-\alpha_t}(1 - \epsilon_t) + e^{\alpha_t}\epsilon_t
$$

by setting its derivative with respect to $\alpha_t$ to zero gives:

$$
\alpha_t = \frac{1}{2}\ln\!\left(\frac{1 - \epsilon_t}{\epsilon_t}\right)
$$

More accurate learners earn stronger votes; a learner at $\epsilon_t = 0.5$ (pure chance) receives $\alpha_t = 0$.

### c. Updating Sample Weights to Spotlight Mistakes

With $H_t(x) = \sum_{s=1}^{t}\alpha_s h_s(x)$, the factorization $e^{-y H_t(x)} = e^{-y H_{t-1}(x)} \cdot e^{-\alpha_t y h_t(x)}$ naturally defines the next normalized sample distribution:

$$
D_{t+1}(i) = \frac{D_t(i)\,\exp\!\big(-\alpha_t y^{(i)} h_t(x^{(i)})\big)}{Z_t}
$$

where $Z_t$ ensures $\sum_i D_{t+1}(i) = 1$. Correctly classified samples shrink by $e^{-\alpha_t}$ while misclassified ones grow by $e^{+\alpha_t}$. Under this updated distribution, finding the next weak learner that best lowers overall exponential loss reduces to minimizing ordinary weighted 0–1 error on $D_{t+1}$.

```python title="Vanilla Implementation"
import numpy as np

def fit_stump(X: np.ndarray, y: np.ndarray, weights: np.ndarray):
    """Find the best one-level decision stump under sample weights."""
    best_err, best_stump = float("inf"), None
    _, d = X.shape
    for j in range(d):
        for thr in np.unique(X[:, j]):
            for polarity in (1, -1):
                pred = np.where(polarity * (X[:, j] - thr) >= 0, 1, -1)
                err = float(np.sum(weights[pred != y]))
                if err < best_err:
                    best_err, best_stump = err, (j, float(thr), polarity)
    return best_stump, best_err

def fit_adaboost(X: np.ndarray, y: np.ndarray, n_rounds: int = 20):
    """Binary AdaBoost with decision stumps (labels y in {-1, +1})."""
    n = len(X)
    w = np.full(n, 1.0 / n)
    ensemble = []
    for _ in range(n_rounds):
        stump, err = fit_stump(X, y, w)
        err = np.clip(err, 1e-10, 1.0 - 1e-10)
        if err >= 0.5:
            break
        alpha = 0.5 * np.log((1.0 - err) / err)
        j, thr, pol = stump
        pred = np.where(pol * (X[:, j] - thr) >= 0, 1, -1)
        w *= np.exp(-alpha * y * pred)
        w /= w.sum()
        ensemble.append((alpha, stump))
    return ensemble
```

### d. Strengths and Noise Sensitivity of AdaBoost

- **Strengths**: Fast, minimal tuning, works with any weak learner, and often keeps expanding classification margins even after training error hits zero.
- **Weakness**: Because exponential loss penalizes misclassifications exponentially, a handful of mislabeled outliers accumulate enormous weights and can distort the entire ensemble.

---

## 4. Generalizing from Reweighting to Gradient Boosted Trees (GBDT)

AdaBoost ties sequential error correction tightly to exponential loss and sample reweighting, making it awkward for regression and brittle to label noise. **Gradient Boosted Decision Trees (GBDT)** elevate the exact same idea to any differentiable loss $L$: rather than reweighting examples, each new tree fits the **negative gradient** of the loss with respect to the current ensemble's predictions.

Under squared error regression, that negative gradient is simply the residual $y - F_{t-1}(x)$—each new tree literally learns the leftover error missed by all earlier trees. Viewed this way, GBDT performs **gradient descent in function space**, and pairing it with noise-robust losses, second-order Taylor approximations, and tree regularization powers modern tabular workhorses like XGBoost and LightGBM.
