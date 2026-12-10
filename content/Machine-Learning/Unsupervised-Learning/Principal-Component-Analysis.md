---
title: Principal Component Analysis (PCA)
draft: "false"
tags:
  - Machine-Learning
  - Unsupervised-Learning
  - Dimensionality-Reduction
aliases:
  - PCA
  - Principal Component Analysis
lang: en
translationKey: ml-pca
---

## 1. Retaining Key Signal in Fewer Dimensions When Features Are Redundant

Real datasets often carry dozens or thousands of features with heavy redundancy—such as measuring area in both square meters and square feet, or recording strongly correlated neighboring pixels. High dimensionality slows training, bloats storage, dilutes distance metrics, and blocks 2D/3D visualization.

**Principal Component Analysis (PCA)** is the classical linear dimensionality reduction method: it finds a smaller set of mutually orthogonal axes (**principal components**) and projects high-dimensional examples onto that lower-dimensional subspace while preserving as much variation in the data as possible.

## 2. Formalizing Information Preservation as Max Variance and Min Reconstruction Error

Among all candidate projection directions, two natural geometric criteria define "keeping the most information":

1. **Maximum variance**: Projecting examples onto a unit direction $u$ ($\|u\|_2 = 1$) should keep the projected coordinates spread as widely apart as possible—if projections collapse onto one spot, distinctions between samples vanish.
2. **Minimum reconstruction error**: If we compress each point to a scalar $z^{(i)} = u^T x^{(i)}$ and reconstruct it linearly as $\hat{x}^{(i)} = z^{(i)} u$, the best axis minimizes the total squared orthogonal distance $\sum_i \|x^{(i)} - \hat{x}^{(i)}\|_2^2$ from points to the line.

![[ml-pca-geometry-en.svg]]

> [!eureka] Why Both Criteria Are Identical: The Pythagorean Theorem
> Center the data to zero mean ($\sum_i x^{(i)} = 0$). For every example $x^{(i)}$, the origin $O$, the point $x^{(i)}$, and its orthogonal projection $\hat{x}^{(i)}$ form a right triangle:
> $$
> \|x^{(i)}\|_2^2 = \|z^{(i)}\|_2^2 + \|e^{(i)}\|_2^2
> $$
> Summing over all examples, the left-hand side $\sum_i \|x^{(i)}\|_2^2$ depends solely on the raw data and stays constant regardless of $u$. Therefore, **maximizing projected variance $\frac{1}{m}\sum_i \|z^{(i)}\|_2^2$ is algebraically identical to minimizing orthogonal reconstruction error $\frac{1}{m}\sum_i \|e^{(i)}\|_2^2$**.

Although PCA also fits a line through a cloud of points, it differs fundamentally from [[Linear-Regression|linear regression]]: linear regression predicts a target $y$ by minimizing **vertical residuals along the $y$-axis**, whereas PCA treats all coordinates symmetrically and minimizes **perpendicular distance** to the subspace.

---

## 3. Solving for Principal Components via Eigendecomposition or SVD

### a. From Maximum Variance to the Covariance Eigenvalue Equation

Let $X \in \mathbb{R}^{m \times d}$ be the zero-centered data matrix, with sample covariance matrix:

$$
\Sigma = \frac{1}{m}X^T X
$$

Projecting onto unit vector $u$ gives coordinates $z = Xu$, whose variance is the quadratic form:

$$
\text{Var}(Xu) = \frac{1}{m}\|Xu\|_2^2 = u^T\left(\frac{1}{m}X^T X\right)u = u^T \Sigma u
$$

Maximizing $u^T \Sigma u$ subject to $u^T u = 1$ via the Lagrangian $L(u, \lambda) = u^T \Sigma u - \lambda(u^T u - 1)$ and setting the gradient to zero yields the **eigenvalue equation**:

$$
\Sigma u = \lambda u
$$

Substituting back shows $u^T \Sigma u = \lambda u^T u = \lambda$:
- The **first principal component $u_1$** is the unit eigenvector of $\Sigma$ with the largest eigenvalue $\lambda_1$, and its variance equals $\lambda_1$.
- Because $\Sigma$ is real symmetric positive semidefinite, eigenvectors are mutually orthogonal; the **top $k$ principal components** $U_k = [u_1, \dots, u_k]$ are simply the eigenvectors corresponding to the $k$ largest eigenvalues.

### b. Centering, Projection, and Reconstruction via SVD

In practice, computing the **Singular Value Decomposition (SVD)** directly on centered $X = P S V^T$ avoids forming the $d \times d$ covariance matrix and improves numerical stability. The top $k$ right singular vectors (columns of $V$) give $U_k$, with component variances $\lambda_j = S_j^2 / m$:

1. **Preprocess**: Subtract the mean of every feature to center $X$; if feature scales differ sharply (e.g., age vs. income), also divide by standard deviation so large-scale columns do not dominate variance.
2. **Extract top $k$ components**: Run SVD on centered $X$ and keep the first $k$ right singular vectors as $U_k \in \mathbb{R}^{d \times k}$.
3. **Project**: Compress $d$-dimensional inputs into $k$-dimensional coordinates $Z = X U_k \in \mathbb{R}^{m \times k}$.
4. **Reconstruct** (optional, for compression or denoising): Map back into original space via $\hat{X} = Z U_k^T$, discarding only small fluctuations along the dropped $d - k$ orthogonal axes.

```python title="Vanilla Implementation"
import numpy as np

def pca_fit_transform(X: np.ndarray, k: int, standardize: bool = False):
    """SVD-based PCA returning (projected Z, top-k basis U_k, explained variance ratios)."""
    Xc = X - X.mean(axis=0)
    if standardize:
        std = np.where(Xc.std(axis=0) > 0, Xc.std(axis=0), 1.0)
        Xc = Xc / std

    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    U_k = vt[:k].T
    Z = Xc @ U_k
    explained_ratio = (s ** 2) / np.sum(s ** 2)
    return Z, U_k, explained_ratio[:k]
```

---

## 4. Selecting the Target Dimension and Recognizing PCA's Boundaries

The target dimension $k$ is usually chosen by **cumulative explained variance**—keeping the smallest $k$ whose captured variance fraction exceeds a target threshold $\tau$ (commonly $95\%$ or $99\%$):

$$
\frac{\sum_{j=1}^{k}\lambda_j}{\sum_{j=1}^{d}\lambda_j} \ge \tau
$$

Keep two important limitations in mind when applying PCA:
- **Unsupervised variance ignores labels**: PCA never sees downstream prediction targets. If a low-variance direction happens to carry the decisive class signal, PCA may discard it as noise.
- **Strictly linear subspaces**: PCA only rotates and projects linearly. If data lies along a curved nonlinear manifold (such as a Swiss roll), linear projection flattens distinct folds on top of each other; nonlinear methods like Kernel PCA, t-SNE, or UMAP are needed instead.
