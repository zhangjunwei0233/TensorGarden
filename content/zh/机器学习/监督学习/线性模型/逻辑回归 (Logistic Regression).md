---
title: 逻辑回归 (Logistic Regression)
draft: "false"
tags:
  - 机器学习
  - 监督学习
  - 线性模型
aliases:
  - 逻辑回归
  - Logistic Regression
  - Softmax回归
lang: zh
translationKey: ml-logistic-regression
---

## 1. 线性回归为何不适用于离散分类问题

在二分类任务中，标签 $y \in \{0, 1\}$ 是离散类别（例如“正常邮件 / 垃圾邮件”）。如果硬拿 [[线性回归 (Linear Regression)|线性回归]] $z = w^T x + b$ 去拟合 $0$ 和 $1$，会立刻撞上两个硬伤：

1. **输出范围不受控**：线性打分 $z$ 可以跑到 $(-\infty, +\infty)$，既无法解释成概率，也会被极端离群的正确样本严重拉偏整条直线；
2. **语义错位**：一个已经被远远分对的样本（比如 $y=1$ 且 $z=10$），在均方误差下反而会受到巨大惩罚，逼迫边界往反方向退让。

因此我们需要一座桥梁：保留简洁的线性打分 $z = w^T x + b$，但再套一个单调光滑的挤压函数，把任意实数压进 $(0, 1)$ 区间，直接解释成“属于正类的概率”。

## 2. 用 Sigmoid 映射概率并以交叉熵求解二分类

### a. 从线性打分到概率边界的 Sigmoid 变换

这座桥梁就是 **Sigmoid 函数**（又称 Logistic 函数）：

$$
h_\theta(x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = w^T x + b
$$

![[ml-logistic-sigmoid-multiclass.svg]]

- $h_\theta(x)$ 表示条件概率 $P(y=1 \mid x; \theta)$；
- 当 $z > 0$ 时 $\sigma(z) > 0.5$，判为正类；当 $z < 0$ 时 $\sigma(z) < 0.5$，判为负类；
- 满足 $w^T x + b = 0$ 的点构成一条线性**决策边界**（超平面），把特征空间一分为二。

### b. 从极大似然导出的交叉熵损失与梯度

如果把 $\sigma(w^T x + b)$ 直接塞进均方误差，得到的损失函数是**非凸**的（充满局部极小值），且在预测错得离谱时由于 Sigmoid 两端导数趋近于 0，梯度反而会“瘫痪”。

从概率视角出发，每条样本服从伯努利分布 $P(y \mid x) = \hat{p}^y (1-\hat{p})^{1-y}$（记 $\hat{p} = h_\theta(x)$）。让全部训练样本的联合出现概率（似然）最大，等价于最小化**负对数似然**——即**二元交叉熵损失**（Binary Cross-Entropy / Log Loss）：

$$
J(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)}\log h_\theta(x^{(i)}) + \big(1 - y^{(i)}\big)\log\big(1 - h_\theta(x^{(i)})\big)\Big]
$$

这个损失不仅严格**凸**（保证梯度下降能找到全局最优），而且惩罚直觉极佳：真实标签为 $1$ 时，预测概率越接近 $0$，损失 $-\log(\hat{p})$ 趋向正无穷，梯度反而最大——错得越离谱，纠偏力度越强。

对 $J(\theta)$ 求导后，Sigmoid 的导数 $\sigma'(z) = \sigma(z)(1-\sigma(z))$ 恰好与对数的分母完美约掉：

$$
\nabla_w J = \frac{1}{m} X^T\big(h_\theta(X) - y\big), \qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^m \big(h_\theta(x^{(i)}) - y^{(i)}\big)
$$

形式上竟然和线性回归的梯度一模一样，只是把预测值从线性输出换成了 $\sigma(Xw + b)$。不过逻辑回归没有正规方程那样的闭式解析解，通常用梯度下降或二阶拟牛顿法（如 L-BFGS）迭代求解，并配合 L2 / L1 正则化防止权重发散（尤其是在线性完全可分的数据上，不加正则权重会被推向无穷大）。

```python title="Vanilla 实现"
import numpy as np

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))

def fit_logistic_regression(
    X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000, l2: float = 0.0
) -> tuple[np.ndarray, float]:
    """批量梯度下降训练二分类逻辑回归（带可选 L2 正则）。"""
    m, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        err = p - y
        w -= lr * ((X.T @ err) / m + (l2 / m) * w)
        b -= lr * float(np.mean(err))
    return w, b
```

> [!eureka] 逻辑回归的名字为什么叫“回归”？
> 把概率 $p = \sigma(w^T x + b)$ 反解出来，会得到 $\ln\frac{p}{1-p} = w^T x + b$。左边叫做**对数几率**（Log-Odds / Logit），它是一个取值范围为 $(-\infty, +\infty)$ 的连续量。逻辑回归本质上是在用线性模型去**回归**样本的对数几率，再反过来读出分类概率。

---

## 3. 将二分类推广到多分类的拆解策略与 Softmax

当类别扩展到 $K$ 类（$y \in \{1, \dots, K\}$），有两条思路：

### a. 化归为多个二分类器（OvR 与 OvO）

- **一对多**（One-vs-Rest, OvR）：为每个类别训练一个“是不是第 $k$ 类”的二分类器，共 $K$ 个；推理时取打分最高者。缺点是每个分类器都面临正负样本不平衡。
- **一对一**（One-vs-One, OvO）：给任意两类配对训练，共 $\binom{K}{2}$ 个分类器，推理时投票胜出。类别均衡但分类器数量随 $K^2$ 增长。

### b. 一步输出类别分布的 Softmax 回归

更直接的做法（也是现代深度学习的标配）是为每一类分别配一组权重，直接算出长度为 $K$ 的打分向量 $z = Wx + b$，再用 **Softmax** 一次性归一化成总和为 $1$ 的概率分布（见上图右侧）：

$$
P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

同样由极大似然导出**多分类交叉熵损失**（注意最前面的负号，保证概率越低、损失越大）：

$$
\ell_{\text{CE}}(x, y; W, b) = -\sum_{k=1}^{K} \mathbb{I}_{[y=k]} \log P(y = k \mid x) = -\log \frac{e^{z_y}}{\sum_{j=1}^{K} e^{z_j}}
$$

当 $K=2$ 时，Softmax 回归严格退化回二分类 Sigmoid 逻辑回归。

---

## 4. 面对类别不平衡与边界留白不足的局限

- **类别不平衡**：当正负样本极度悬殊时，默认 $0.5$ 阈值会偏向多数类。实践中有两条路：在推理阶段结合 [[监督学习基本模式#4. 根据任务特性选择恰当的评估指标|PR / ROC 曲线]] 调整分类阈值（代价敏感决策），或在训练阶段给少数类更高样本权重 / 采用过采样（SMOTE）与欠采样。
- **只看“分对”，不显式追求“分得宽”**：当数据线性可分时，存在无数条都能把训练集 100% 分开的超平面。哪一条在未知测试集上最稳妥？沿着“让边界离两类样本都尽可能远”这条直觉走下去，就引出了 [[支持向量机 (Support Vector Machine, SVM)|支持向量机 (SVM)]]。
