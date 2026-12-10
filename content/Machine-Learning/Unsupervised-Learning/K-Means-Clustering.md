---
title: K-Means Clustering
draft: "false"
tags:
  - Machine-Learning
  - Unsupervised-Learning
  - Clustering
aliases:
  - K-Means
  - K-Means Clustering
lang: en
translationKey: ml-kmeans
---

## 1. Defining Compact Clusters via Within-Cluster Squared Distance

Given unlabeled examples $\{x^{(1)}, \dots, x^{(m)}\}$, partitioning them into $K$ natural clusters first requires a mathematical definition of a "good" grouping.

Intuitively, points placed in the same cluster should sit close together. Assigning each cluster $j$ a representative center (centroid) $\mu_j$ and recording each sample's cluster index $c^{(i)} \in \{1, \dots, K\}$ lets us score the partition by the average squared distance from every point to its assigned centroid—the **distortion objective**:

$$
J(c, \mu) = \frac{1}{m}\sum_{i=1}^{m}\left\|x^{(i)} - \mu_{c^{(i)}}\right\|_2^2
$$

Smaller $J$ means tighter, more compact clusters. Simultaneously optimizing over all discrete assignments $c$ and continuous centroids $\mu$ is combinatorially NP-hard, making brute-force search infeasible even for modest datasets.

## 2. Alternating Between Assignment and Centroid Updates

Rather than solving for $c$ and $\mu$ jointly, **K-Means** locks one set of variables at a time, solves for the other in exact closed form, and repeats until nothing moves:

![[ml-kmeans-loop-en.svg]]

1. **Assignment step** (fix $\mu$, optimize $c$): assign each point to its closest centroid in Euclidean distance:
   $$
   c^{(i)} = \arg\min_{j \in \{1, \dots, K\}} \left\|x^{(i)} - \mu_j\right\|_2^2
   $$
2. **Update step** (fix $c$, optimize $\mu$): move each centroid to the arithmetic mean of all points currently assigned to it (with $S_j = \{i \mid c^{(i)} = j\}$):
   $$
   \mu_j = \frac{1}{|S_j|}\sum_{i \in S_j} x^{(i)}
   $$

> [!eureka] Why Alternating Updates Must Converge: Coordinate Descent & Hard EM
> The distortion $J(c, \mu)$ is bounded below by $0$, and both steps—picking the closest center and taking the cluster mean—are guaranteed never to increase $J$. Since only finitely many discrete partitions exist, K-Means always terminates in a finite number of iterations. Structurally, it is block **coordinate descent**, and also the hard-assignment limit of Expectation-Maximization (EM) for Gaussian Mixture Models.

```python title="Vanilla Implementation"
import numpy as np

def kmeans(X: np.ndarray, k: int, max_iters: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """K-Means clustering initialized from random samples; returns (labels, centroids)."""
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()

    for _ in range(max_iters):
        # 1. Assignment step: pick nearest centroid per point
        dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)

        # 2. Update step: recompute each non-empty cluster mean
        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    return labels, centroids
```

---

## 3. Avoiding Poor Local Optima and Choosing K in Practice

Because $J(c, \mu)$ is non-convex, K-Means can converge to suboptimal **local minima** (for instance, splitting one genuine cluster across two centroids while merging two other clusters into one). It also requires choosing $K$ upfront.

### a. Multiple Restarts and K-Means++ Initialization

- **Multiple random restarts**: Run K-Means dozens of times from different random $K$-point subsets of the data and keep the partition with the lowest final distortion $J$.
- **K-Means++**: Pick the first centroid uniformly at random, then choose each subsequent centroid with probability proportional to its squared distance $D(x)^2$ from the nearest already-chosen centroid. Spreading initial centers apart sharply reduces poor local minima and speeds up convergence.

### b. Balancing Cluster Count with the Elbow Method and Silhouette Score

Increasing $K$ always reduces $J$ (reaching $J = 0$ at the trivial extreme $K = m$), so minimum distortion alone cannot select $K$.

![[ml-kmeans-elbow-en.svg]]

- **Elbow method**: Plot $J$ against $K$ and look for a clear bend where further splits yield sharply diminishing reductions in distortion.
- **Silhouette score**: When the elbow is ambiguous, evaluate how much closer each point is to its own cluster than to the nearest neighboring cluster (scores near $1$ indicate tight, well-separated clusters). Downstream application requirements often guide $K$ directly as well.

---

## 4. Geometric Assumptions and Sensitivity to Outliers

K-Means' speed comes with clear structural limits:

- **Convex, roughly spherical clusters**: Assigning by Euclidean distance always produces straight-line Voronoi boundaries. Non-convex shapes like concentric rings or two moons get sliced straight through the middle (right panel above), requiring graph-based spectral clustering or density-based DBSCAN instead.
- **Scale and outlier sensitivity**: Large-scale features dominate Euclidean distance, so standardize features beforehand; squared distances also let extreme outliers pull centroids far off center (mitigated by K-Medoids using cluster medians).
