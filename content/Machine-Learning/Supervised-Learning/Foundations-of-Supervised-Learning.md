---
title: Foundations of Supervised Learning
draft: "false"
tags:
  - Machine-Learning
  - Supervised-Learning
aliases:
  - Empirical Risk Minimization
  - ERM
  - Bias-Variance Tradeoff
lang: en
translationKey: ml-foundations
---

## 1. Approximating Expected Risk from Finite Training Data

Supervised learning observes a finite sample $D_n = \{(x^{(i)}, y^{(i)})\}_{i=1}^n$ drawn i.i.d. from an unknown joint distribution $P(x, y)$. Given a loss function $\ell(f(x), y)$ that scores how wrong a single prediction is (for example, squared error $(f(x) - y)^2$ in regression), what we truly want to minimize is the average error across the entire underlying distribution—the **expected risk**:

$$
R(f) = \mathbb{E}_{(x, y) \sim P}\big[\ell(f(x), y)\big]
$$

The best theoretically achievable function $f^*$ is called the **Bayes-optimal model**, and its risk $R(f^*)$ is an irreducible floor dictated by intrinsic noise in the data.

Because $P$ is unknown, $R(f)$ cannot be computed directly. Algorithms therefore minimize the average loss over the observed training set instead—**Empirical Risk Minimization (ERM)**:

$$
\hat{R}_n(f) = \frac{1}{n}\sum_{i=1}^{n}\ell\big(f(x^{(i)}), y^{(i)}\big)
$$

## 2. Decomposing Excess Risk into Bias, Variance, and Optimization Error

When training data contains noise, driving $\hat{R}_n(f)$ all the way to zero fits the noise along with the signal, causing poor predictions on unseen inputs (**overfitting**). What actually governs test performance is the **excess risk** $R(\hat{f}_{\mathcal{F}, n, T}) - R(f^*)$ between the trained model and the theoretical optimum.

Three choices shape that model: the hypothesis class $\mathcal{F}$ (model family), the dataset size $n$, and the optimization budget $T$. Splitting the total gap into three telescopes reveals exactly where performance is being lost:

$$
R(\hat{f}_{\mathcal{F}, n, T}) - R(f^*)
= \big[R(\hat{f}_{\mathcal{F}, n, T}) - R(\hat{f}_{\mathcal{F}, n})\big]
+ \big[R(\hat{f}_{\mathcal{F}, n}) - R(f^*_{\mathcal{F}})\big]
+ \big[R(f^*_{\mathcal{F}}) - R(f^*)\big]
$$

![[ml-error-decomposition-en.svg]]

Reading from right to left, the three terms correspond to **approximation**, **generalization**, and **optimization** error:

- **Approximation error (Bias)** $R(f^*_{\mathcal{F}}) - R(f^*)$: Even with infinite data, a model class that is too rigid (such as fitting a straight line to curved data) systematically misses the truth (**underfitting**). Remedy: increase model capacity or engineer richer features.
- **Generalization error (Variance)** $R(\hat{f}_{\mathcal{F}, n}) - R(f^*_{\mathcal{F}})$: The model class is expressive enough, but finite noisy data pulls the fitted solution away from $f^*_{\mathcal{F}}$ (**overfitting**). Remedy: gather more data or add regularization to constrain model freedom.
- **Optimization error** $R(\hat{f}_{\mathcal{F}, n, T}) - R(\hat{f}_{\mathcal{F}, n})$: The solver stops short of the empirical minimum (poor learning rate or too few iterations). For convex objectives like linear and logistic regression, this term is usually negligible.

> [!eureka] One Decomposition Unifies Classical Machine Learning
> Almost every modeling technique targets one of these three gaps directly:
> - **Polynomial features, kernels, and deep networks** expand $\mathcal{F}$ to lower **bias**;
> - **L1/L2 regularization, tree pruning, and [[Bagging]]** constrain or average models to lower **variance**;
> - **[[Boosting]]** and **[[Bagging]]** attack bias and variance along two complementary ensemble axes.

---

## 3. Selecting Generalizing Models with Held-Out Validation Data

Training error always favors more complex models, so fair comparison requires evaluating candidates on data kept strictly out of parameter fitting. Three standard splitting strategies balance computational cost against statistical stability:

![[ml-data-splitting-en.svg]]

- **Hold-out**: Split the dataset once into training and validation subsets (e.g., 80% / 20%). Fast and cheap, though the estimate can fluctuate depending on how a single random split lands.
- **K-Fold Cross-Validation**: Partition the data into $K$ equal folds, rotate each fold once as validation while training on the remaining $K - 1$ folds, and average the $K$ validation scores. Every example is used for both training and evaluation, making it the default choice on small-to-medium datasets (the special case $K = n$ is **Leave-One-Out**).
- **Bootstrap**: Draw $n$ samples **with replacement** from a dataset of size $n$ to form a training set. Each resample covers roughly $63.2\%$ of unique examples, leaving the remaining $36.8\%$ as a built-in **out-of-bag (OOB)** validation set. This is especially handy when data is scarce and forms the sampling core of [[Bagging]] and Random Forests.

> [!note] Why does a bootstrap resample cover roughly 63.2% of original examples?
> The probability that a specific example is never picked across $n$ independent draws with replacement is $\left(1 - \frac{1}{n}\right)^n$, which converges to $\frac{1}{e} \approx 36.8\%$ as $n$ grows. Hence about $1 - 36.8\% = 63.2\%$ of unique examples appear in the training set.

---

## 4. Choosing Evaluation Metrics Matched to the Task

### a. Squared and Absolute Errors for Regression

For continuous targets, **Mean Squared Error (MSE)** penalizes large outliers heavily, whereas **Mean Absolute Error (MAE)** grows linearly and stays more robust to extreme points:

$$
\text{MSE} = \frac{1}{n}\sum_{i=1}^n \big(f(x^{(i)}) - y^{(i)}\big)^2, \qquad
\text{MAE} = \frac{1}{n}\sum_{i=1}^n \big|f(x^{(i)}) - y^{(i)}\big|
$$

### b. Confusion Matrix, Precision, and Recall for Classification

**Accuracy** (fraction of correct predictions) is intuitive, yet breaks down under severe class imbalance: if fraudulent transactions make up 0.1% of traffic, predicting "legitimate" on every single input achieves 99.9% accuracy while catching zero fraud.

To see *which* mistakes a classifier makes, break predictions down into the four cells of a **confusion matrix**:

| | Predicted Positive | Predicted Negative |
| :--- | :---: | :---: |
| **Actual Positive** | **TP** (True Positive) | **FN** (False Negative / Miss) |
| **Actual Negative** | **FP** (False Positive / False Alarm) | **TN** (True Negative) |

From these four counts come two competing metrics—**Precision** (what fraction of positive predictions are genuinely positive) and **Recall** (what fraction of all true positives the model catches):

$$
P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}
$$

Their harmonic mean gives the **$F_1$ score**; when misses and false alarms carry unequal costs, **$F_\beta$** weights Recall by $\beta > 1$ or Precision by $\beta < 1$:

$$
F_1 = \frac{2PR}{P + R}, \qquad
F_\beta = \frac{(1 + \beta^2)PR}{\beta^2 P + R} = \frac{1 + \beta^2}{P^{-1} + \beta^2 R^{-1}}
$$

### c. Threshold-Dependent ROC and PR Curves

Most classifiers output a continuous score $s \in [0, 1]$ and turn it into a label using a threshold $t$. Moving $t$ shifts all four confusion regions simultaneously:

![[ml-classification-eval-en.svg]]

- **ROC Curve**: Plots True Positive Rate $\text{TPR} = \frac{TP}{TP + FN}$ (Recall / sensitivity) against False Positive Rate $\text{FPR} = \frac{FP}{FP + TN}$ ($1 - \text{specificity}$) as $t$ sweeps from $1$ down to $0$. The area under the curve (**AUROC**) equals the probability that a random positive example is scored higher than a random negative one ($0.5$ = random guessing, $1.0$ = perfect ranking).
- **PR Curve**: Plots Precision against Recall. When positives are extremely rare, massive counts of TN keep FPR deceptively tiny even when false alarms overwhelm true hits; **PR curves** expose that false-alarm burden far more honestly.
