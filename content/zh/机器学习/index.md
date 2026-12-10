---
title: 机器学习
draft: "false"
tags:
  - 机器学习
aliases:
  - 机器学习
  - Machine Learning
lang: zh
translationKey: ml-index
---

传统编程由人直接写明“如果……那么……”的显式规则；**机器学习**（Machine Learning）则把思路反过来——只给出数据与衡量好坏的标准，让计算机自己从数据里拟合规律，用来预测未知样本或发现隐藏结构。

根据训练数据是否附带“标准答案”（标签），基础机器学习主要分为两大范式：

## 1. [[zh/机器学习/监督学习/index|监督学习（Supervised Learning）]]

输入样本 $x$ 附带真实标签 $y$，目标是学出一个映射 $f: X \to Y$，使它在**未见过的新数据**上依然准确。

- **[[监督学习基本模式|监督学习基本模式]]**：搭建所有监督模型通用的思考框架——如何衡量预测好坏、诊断泛化问题并公平比较方案。
- **线性模型**：[[线性回归 (Linear Regression)|线性回归]]、[[逻辑回归 (Logistic Regression)|逻辑回归]]、[[支持向量机 (Support Vector Machine, SVM)|支持向量机 (SVM)]]。
- **树与集成模型**：[[决策树 (Decision Tree)|决策树]]、[[Bagging算法|Bagging 算法]]、[[Boosting算法|Boosting 算法]]。
- **网络模型**：[[神经网络 (Neural Networks)|神经网络]]。

## 2. [[zh/机器学习/无监督学习/index|无监督学习（Unsupervised Learning）]]

数据只有输入 $x$、没有标签，目标是挖掘数据内部的自然分组或低维结构。

- **聚类**：[[K-Means 聚类 (K-Means Clustering)|K-Means 聚类]]——按相似度把样本自动归成若干群组。
- **降维**：[[主成分分析 (Principal Component Analysis, PCA)|主成分分析 (PCA)]]——去掉冗余维度，用更少的坐标保留数据的主要变化。
