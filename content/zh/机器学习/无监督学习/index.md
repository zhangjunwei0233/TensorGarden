---
title: 无监督学习
draft: "false"
tags:
  - 机器学习
aliases:
  - 无监督学习
  - Unsupervised Learning
lang: zh
translationKey: ml-unsupervised
---

**无监督学习**（Unsupervised Learning）只拿到原始输入 $\{x^{(i)}\}_{i=1}^n$，没有任何人工标注。没有“标准答案”可对照，算法只能依靠样本彼此之间的距离远近与分布形状，回答两个基本问题：哪些样本自然地聚在一起，以及高维数据里哪些方向真正承载了主要信息。

## 两类基础问题

- **聚类**（Clustering）：根据样本间的相似度把数据自动划成若干群组，用来发现数据中隐藏的自然类别。
  - [[K-Means 聚类 (K-Means Clustering)|K-Means 聚类]]：在“把点分给最近中心”与“重新计算中心位置”之间反复交替，找到紧凑的簇划分。
- **降维**（Dimensionality Reduction）：在尽量少丢信息的前提下，把高维特征压缩到更少的坐标维度上，方便去冗余、加速后续建模或做二维可视化。
  - [[主成分分析 (Principal Component Analysis, PCA)|主成分分析 (PCA)]]：寻找数据变化最剧烈的正交投影方向，用低维坐标紧凑表达原始样本。
