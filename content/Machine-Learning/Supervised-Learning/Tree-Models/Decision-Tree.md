---
title: Decision Tree
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
  - Tree-Models
aliases:
  - Decision Tree
  - CART
lang: en
translationKey: ml-decision-tree
---

## 1. Partitioning Feature Space into Pure Regions via Sequential Tests

Many real-world decisions resemble a flowchart: check one attribute, branch on the outcome, ask a follow-up question, and repeat until a verdict is clear. A **decision tree** formalizes classification as a top-down hierarchy—each internal node tests one feature, each branch represents an outcome, and each leaf outputs a predicted class.

![[ml-decision-tree-split-en.svg]]

Building a tree follows a simple recursive procedure:
1. Pick the feature $A^*$ that best purifies the current dataset $\mathcal{D}$;
2. Split $\mathcal{D}$ into child subsets according to the outcomes of $A^*$;
3. Recurse on each child until all samples in a subset share the same class, or no useful splits remain (assigning the majority class as a leaf).

> [!eureka] Geometry of a Decision Tree: Axis-Aligned Rectangles
> Every single-feature threshold split cuts feature space along a hyperplane **orthogonal to one coordinate axis** (right side above). Two hallmark traits follow immediately:
> - **No feature scaling required**: monotonic rescaling leaves sort order and splits untouched;
> - **Awkward on diagonal boundaries**: approximating a simple slanted line requires a staircase of many axis-aligned splits.

```python title="Vanilla Implementation"
from collections import Counter
import numpy as np

def gini(y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    counts = Counter(y)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())

def build_tree(X: np.ndarray, y: np.ndarray, max_depth: int = 4, depth: int = 0) -> dict:
    """Minimal binary CART-style classification tree using Gini impurity."""
    majority = Counter(y).most_common(1)[0][0]
    if depth >= max_depth or len(set(y)) <= 1:
        return {"leaf": majority}

    best_score, best_feat, best_thr = float("inf"), None, None
    n, d = X.shape
    for j in range(d):
        vals = np.unique(X[:, j])
        for thr in (vals[:-1] + vals[1:]) / 2.0:
            left = X[:, j] <= thr
            score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / n
            if score < best_score:
                best_score, best_feat, best_thr = score, j, float(thr)

    if best_feat is None:
        return {"leaf": majority}
    mask = X[:, best_feat] <= best_thr
    return {
        "feat": best_feat,
        "thr": best_thr,
        "left": build_tree(X[mask], y[mask], max_depth, depth + 1),
        "right": build_tree(X[~mask], y[~mask], max_depth, depth + 1),
    }
```

---

## 2. Selecting the Best Split with Information Gain or Gini Impurity

Every split aims to make child subsets as **class-pure** as possible. Two classical criteria measure impurity—one from information theory, one from probability.

### a. Information Gain and Gain Ratio from Entropy Reduction

For a dataset $\mathcal{D}$ spanning $K$ classes with proportions $p_k$, **entropy** measures label uncertainty:

$$
H(\mathcal{D}) = -\sum_{k=1}^{K} p_k \log_2 p_k
$$

Entropy drops to $0$ for a pure set and peaks when classes are evenly mixed. Splitting $\mathcal{D}$ by attribute $A$ yields child subsets $\mathcal{D}_{|A=a}$; their weighted average entropy is the **conditional entropy** $H(\mathcal{D} \mid A)$, and the net drop in uncertainty is **Information Gain** (used by ID3):

$$
IG(\mathcal{D}, A) = H(\mathcal{D}) - \sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} H(\mathcal{D}_{|A=a})
$$

Raw information gain has a subtle bias: an attribute with many distinct values (in the extreme, a unique sample ID) splits every sample into its own pure leaf, achieving maximum gain while generalizing terribly. To correct for high cardinality, C4.5 normalizes information gain by the attribute's **Intrinsic Value** to form the **Gain Ratio**:

$$
GR(\mathcal{D}, A) = \frac{IG(\mathcal{D}, A)}{IV(\mathcal{D}, A)}, \qquad
IV(\mathcal{D}, A) = -\sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} \log_2 \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|}
$$

> [!eureka] Information Gain Is Mutual Information
> By definition, $IG(\mathcal{D}, A) = H(Y) - H(Y \mid A)$ equals the **mutual information** $I(Y; A)$ between label $Y$ and feature $A$—literally asking how many bits of uncertainty about $Y$ disappear once you learn $A$.

### b. Gini Impurity from Random-Pair Disagreement

CART measures impurity via the **Gini index**—the probability that two examples drawn uniformly from $\mathcal{D}$ belong to different classes:

$$
\text{Gini}(\mathcal{D}) = \sum_{k=1}^{K} p_k(1 - p_k) = 1 - \sum_{k=1}^{K} p_k^2
$$

We pick the split minimizing the weighted child Gini impurity:

$$
\text{Gini}(\mathcal{D}, A) = \sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} \text{Gini}(\mathcal{D}_{|A=a})
$$

Skipping logarithms makes Gini faster to evaluate while delivering virtually identical splits to entropy, making it the default in modern tree implementations.

---

## 3. Controlling Overfitting Through Pre-Pruning and Post-Pruning

Left unconstrained, a tree keeps splitting until every noisy training point sits in its own leaf—zero training error and heavy overfitting. **Pruning** reins in tree complexity along two strategies:

- **Pre-pruning**: Halt growth early whenever a candidate split fails to improve validation accuracy (or enforce limits like maximum depth and minimum leaf size). Fast, yet myopic—sometimes a split looks unhelpful alone until paired with a second split beneath it, risking underfitting.
- **Post-pruning**: Grow a full tree first, then walk bottom-up replacing internal subtrees with single leaves whenever validation accuracy holds steady or improves. Slower to train, but less prone to underfitting and typically better at generalizing.

---

## 4. Moving from High-Variance Single Trees to Random Forests

Even after pruning, a single decision tree remains fragile: adding or removing a handful of samples can swap the root split and reshape the entire tree. In terms of [[Foundations-of-Supervised-Learning#2. Decomposing Excess Risk into Bias, Variance, and Optimization Error|excess risk decomposition]], deep trees have **low bias but high variance**.

Training dozens or hundreds of trees on randomized samples and feature subsets, then aggregating their votes, cancels out that instability—giving rise to **Random Forests** and the broader [[Bagging]] paradigm.

---

## Appendix: Handling Continuous and Missing Attributes

### a. Binary Threshold Search for Continuous Features

Sort observed values of a continuous attribute $A$ as $a^{(1)} < \dots < a^{(m)}$ and form candidate split midpoints:

$$
T_A = \left\{\frac{a^{(i)} + a^{(i+1)}}{2} \;\middle|\; 1 \le i \le m - 1\right\}
$$

Evaluate every threshold $t \in T_A$ and keep the split maximizing binary information gain (or Gini reduction):

$$
IG(\mathcal{D}, A) = \max_{t \in T_A}\left\{H(\mathcal{D}) - \frac{|\mathcal{D}_{|A \ge t}|}{|\mathcal{D}|} H(\mathcal{D}_{|A \ge t}) - \frac{|\mathcal{D}_{|A < t}|}{|\mathcal{D}|} H(\mathcal{D}_{|A < t})\right\}
$$

### b. Fractional Weight Routing for Missing Values

Let $\tilde{\mathcal{D}}$ be the subset of samples with non-missing attribute $A$, where each sample carries weight $w_x$ (initialized to $1$):

1. **Discount split gain**: Multiply the gain computed on $\tilde{\mathcal{D}}$ by the observed-weight fraction $\rho = \frac{\sum_{x \in \tilde{\mathcal{D}}} w_x}{\sum_{x \in \mathcal{D}} w_x}$, i.e., $IG(\mathcal{D}, A) = \rho \cdot IG(\tilde{\mathcal{D}}, A)$.
2. **Distribute missing samples proportionally**: Compute the weight fraction $\tilde{r}_a$ of each value $a$ within $\tilde{\mathcal{D}}$. Observed samples enter their matching branch with unchanged weight; missing samples are sent down *every* branch $a$ with scaled weight $\tilde{r}_a \cdot w_x$.
