---
title: Machine Learning
draft: "false"
tags:
  - Machine-Learning
aliases:
  - Machine Learning
  - ML
lang: en
translationKey: ml-index
---

In traditional programming, humans write explicit rules for every case. **Machine learning** flips that workflow: we supply data and a criterion for measuring quality, and let an algorithm fit patterns directly from experience so it can predict unseen inputs or uncover hidden structure.

Depending on whether the training data comes with ground-truth answers (labels), classical machine learning divides into two main paradigms:

## 1. [[Machine-Learning/Supervised-Learning/index|Supervised Learning]]

Each input $x$ is paired with a known target $y$. The goal is to learn a mapping $f: X \to Y$ that generalizes accurately to unseen examples.

- **[[Foundations-of-Supervised-Learning|Foundations of Supervised Learning]]**: The shared methodology behind every supervised model—measuring error, diagnosing generalization failures, and choosing models fairly.
- **Linear models**: [[Linear-Regression|Linear Regression]], [[Logistic-Regression|Logistic Regression]], [[Support-Vector-Machine|Support Vector Machine (SVM)]].
- **Trees & ensembles**: [[Decision-Tree|Decision Tree]], [[Bagging|Bagging]], [[Boosting|Boosting]].
- **Neural networks**: [[Neural-Networks|Neural Networks]].

## 2. [[Machine-Learning/Unsupervised-Learning/index|Unsupervised Learning]]

Only raw inputs $x$ are available, with no labels. The goal is to discover natural groupings or compact low-dimensional structure inside the data.

- **Clustering**: [[K-Means-Clustering|K-Means Clustering]]—grouping similar points into compact clusters.
- **Dimensionality reduction**: [[Principal-Component-Analysis|Principal Component Analysis (PCA)]]—removing redundant dimensions while keeping the main directions of variation.
