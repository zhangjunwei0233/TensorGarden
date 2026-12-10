---
title: Supervised Learning
draft: "false"
tags:
  - Machine-Learning
aliases:
  - Supervised Learning
lang: en
translationKey: ml-supervised
---

**Supervised learning** works with labeled examples $\{(x^{(i)}, y^{(i)})\}_{i=1}^n$, learning a mapping $f: X \to Y$ that stays accurate on new inputs never seen during training. Depending on whether $y$ is continuous or discrete, tasks divide into **regression** and **classification**.

## Shared Foundations

Before choosing a specific model, every supervised learning problem must answer four tightly linked questions: how to quantify how wrong a prediction is, why fitting training data perfectly can still fail on new data, how to compare candidate models fairly, and which metric actually reflects success for a given task. Together, these four questions form the [[Foundations-of-Supervised-Learning|Foundations of Supervised Learning]].

## Four Classical Model Families

Each family reflects a distinct structural assumption about how inputs map to outputs:

- **Linear models**: Combine features through weighted sums—simple, interpretable, and mathematically clean.
  - [[Linear-Regression|Linear Regression]]: Predict continuous targets, extending to polynomial feature maps and regularization.
  - [[Logistic-Regression|Logistic Regression]]: Convert linear scores into calibrated class probabilities for binary and multi-class tasks.
  - [[Support-Vector-Machine|Support Vector Machine (SVM)]]: Seek the widest separating corridor between classes, extending to nonlinear boundaries via kernels.
- **Tree models**: Partition data through a sequence of simple threshold questions, capturing discrete and nonlinear patterns transparently.
  - [[Decision-Tree|Decision Tree]]: Split recursively on the most purifying feature and control complexity through pruning.
- **Ensemble models**: Individual models can be too rigid or too sensitive to small data fluctuations; ensembles combine multiple models to surpass single-model limits.
  - [[Bagging|Bagging]]: Train diverse models in parallel on resampled data and average or vote to cancel out instability (exemplified by Random Forests).
  - [[Boosting|Boosting]]: Train simple models sequentially so each round repairs the mistakes of earlier rounds.
- **Neural networks**: Stack linear transformations and nonlinear activations layer by layer so the model learns hierarchical representations directly from raw inputs.
  - [[Neural-Networks|Neural Networks]]: From the perceptron's XOR limitation to multilayer architectures and backpropagation.
