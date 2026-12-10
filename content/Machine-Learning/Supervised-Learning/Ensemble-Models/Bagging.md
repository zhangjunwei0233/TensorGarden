---
title: Bagging
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Ensemble-Models
aliases:
  - Bagging
  - Random Forest
lang: en
translationKey: ml-bagging
---

## 1. Averaging Independent Models to Cancel Out Variance

Flexible nonlinear models like deep [[Decision-Tree|decision trees]] fluctuate sharply when the training set changes slightly—a classic symptom of high variance. Averaging predictions across multiple diverse models cancels out those idiosyncratic errors, because different models get pulled in different random directions by sample noise.

A simple identity quantifies the gain: given $T$ base learners each having variance $\sigma^2$ and average pairwise correlation $\rho \in [0, 1]$, the variance of their equal-weight average is:

$$
\text{Var}\!\left(\frac{1}{T}\sum_{t=1}^{T} h_t(x)\right) = \rho\sigma^2 + \frac{1 - \rho}{T}\sigma^2
$$

If models are completely uncorrelated ($\rho = 0$), averaging slashes variance by a factor of $T$; even with partial correlation, raising $T$ and lowering $\rho$ substantially stabilizes predictions while leaving single-model bias essentially intact. **Bagging** (Bootstrap Aggregating) turns this variance-reduction law into a clean parallel algorithm.

![[ml-bagging-vs-boosting-en.svg]]

---

## 2. Training Diverse Learners in Parallel via Bootstrap Resampling

Generating diverse learners ideally requires multiple independent datasets, yet in practice we have only one finite training set $D$. Bagging manufactures $T$ distinct datasets through bootstrap resampling, fits $T$ models independently in parallel, and aggregates their predictions.

### a. Bootstrap Sampling and Built-In Out-of-Bag Validation

Draw $n$ examples **with replacement** from $D$ (of size $n$) to construct a bootstrap dataset $D_t$. Repeating this $T$ times yields datasets $D_1, \dots, D_T$ and independently trained learners $h_1, \dots, h_T$.

From the [[Foundations-of-Supervised-Learning#3. Selecting Generalizing Models with Held-Out Validation Data|bootstrap coverage property]], each $D_t$ contains only about $63.2\%$ of unique examples, leaving roughly $36.8\%$ untouched. Evaluating each example $x$ using only the subset of models that **never saw $x$ during training** gives its out-of-bag prediction:

$$
H^{\text{oob}}(x) = \arg\max_{y \in \mathcal{Y}} \sum_{t=1}^{T} \mathbb{I}\big(h_t(x) = y\big)\cdot \mathbb{I}\big(x \notin D_t\big)
$$

Measuring error across all examples yields the **Out-of-Bag (OOB) error**:

$$
\epsilon^{\text{oob}} = \frac{1}{|D|}\sum_{(x, y) \in D} \mathbb{I}\big(H^{\text{oob}}(x) \neq y\big)
$$

This provides an essentially unbiased generalization estimate for free, without setting aside a separate validation split.

### b. Averaging, Voting, and Stacking Aggregation Strategies

- **Regression (averaging)**: Take the uniform mean $H(x) = \frac{1}{T}\sum_{t=1}^T h_t(x)$ or a normalized weighted average $H(x) = \sum_{t=1}^T w_t h_t(x)$ ($w_t \ge 0,\ \sum w_t = 1$).
- **Classification (voting)**: **Hard voting** picks the majority class label; **soft voting** averages predicted class probabilities before taking the argmax, producing smoother and usually more accurate decisions.
- **Stacking**: Feed base learners' predictions as input features into a second-level **meta-learner**. To prevent the meta-learner from memorizing base-model overfitting, generate its training inputs via out-of-fold cross-validation predictions.

```python title="Vanilla Implementation"
from collections import Counter
import numpy as np

def fit_bagging(X: np.ndarray, y: np.ndarray, base_learner, n_estimators: int = 20, seed: int = 0):
    """Generic Bagging classifier with built-in out-of-bag (OOB) accuracy estimation."""
    rng = np.random.default_rng(seed)
    n = len(X)
    models = []
    oob_votes = [[] for _ in range(n)]

    for _ in range(n_estimators):
        idx = rng.integers(0, n, size=n)
        model = base_learner()
        model.fit(X[idx], y[idx])
        models.append(model)

        in_bag = set(idx.tolist())
        oob_idx = [i for i in range(n) if i not in in_bag]
        if oob_idx:
            preds = model.predict(X[oob_idx])
            for i, p in zip(oob_idx, preds):
                oob_votes[i].append(p)

    valid = [i for i in range(n) if oob_votes[i]]
    oob_acc = np.mean([Counter(oob_votes[i]).most_common(1)[0][0] == y[i] for i in valid])
    return models, float(oob_acc)
```

---

## 3. Randomizing Feature Subsets in Random Forests to Cut Correlation

Revisit the variance formula $\rho\sigma^2 + \frac{1 - \rho}{T}\sigma^2$: as $T$ grows large, the second term disappears, leaving $\rho\sigma^2$ as an irreducible floor. If a dataset contains one or two dominant features, every bagged tree will still pick those same strong features near the root—producing highly correlated trees with large $\rho$.

**Random Forests** add one decisive twist on top of Bagging: **at every node split, sample a random subset of candidate features (commonly $\sqrt{d}$ for classification) and choose the best split solely within that subset.**

Dominant features no longer monopolize every root, giving complementary features room to contribute. Tree-to-tree correlation $\rho$ drops sharply, pushing ensemble variance well below plain Bagging.

> [!eureka] Why Bagging Thrives on Deep Trees Rather Than Linear Models
> Linear and logistic regression already have low variance; their main bottleneck is bias, so bagging them delivers almost no gain. Bagging's ideal partner is a **high-variance, low-bias** base learner such as an unpruned deep decision tree—each tree handles expressiveness while the ensemble smooths away its instability.
