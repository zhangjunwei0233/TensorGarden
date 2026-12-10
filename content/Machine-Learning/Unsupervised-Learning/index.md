---
title: Unsupervised Learning
draft: "false"
tags:
  - Machine-Learning
aliases:
  - Unsupervised Learning
lang: en
translationKey: ml-unsupervised
---

**Unsupervised learning** receives only raw inputs $\{x^{(i)}\}_{i=1}^n$ with no labels attached. Without ground-truth answers to compare against, algorithms rely purely on geometric distances and data spread to answer two fundamental questions: which examples naturally belong together, and which directions in a high-dimensional space carry the meaningful signal.

## Two Core Problems

- **Clustering**: Group unlabeled examples by similarity to uncover latent structure.
  - [[K-Means-Clustering|K-Means Clustering]]: Alternate between assigning points to their nearest center and moving each center to its cluster mean.
- **Dimensionality reduction**: Compress high-dimensional features into fewer coordinates with minimal information loss for de-duplication, faster downstream modeling, or visualization.
  - [[Principal-Component-Analysis|Principal Component Analysis (PCA)]]: Identify orthogonal directions of maximum variance to project data into a compact linear subspace.
