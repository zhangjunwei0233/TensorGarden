---
title: Boosting算法
draft: "false"
tags:
  - 机器学习
  - 监督学习
  - 集成模型
aliases:
  - Boosting
  - Boosting算法
  - AdaBoost
  - GBDT
lang: zh
translationKey: ml-boosting
---

## 1. 从弱学习器出发通过集成逼近任意低误差

训练一个准确率很高的复杂模型往往很难，但构造一个“仅仅比随机猜稍微准一点”的简单模型（例如只有一层切分的决策树桩）却非常容易。在计算学习理论里，这两种能力分别称为**强可学习**与**弱可学习**。

一个令人振奋的经典结论证明，两者在理论上是等价的——只要手头有一批略强于随机猜测的独立基分类器，把它们凑在一起投票，错误率就会随模型数量指数级衰减。设每个二分类基模型 $h_t$ 相互独立且错误率为 $\epsilon < 0.5$，用 $T$ 个模型多数投票构成集成 $H$，由 Hoeffding 不等式可得集成出错的概率上界：

$$
P\big(H(x) \neq f(x)\big)
= \sum_{k=0}^{\lfloor T/2 \rfloor} \binom{T}{k}(1-\epsilon)^k \epsilon^{T-k}
\le \exp\!\left(-\frac{1}{2}T(1 - 2\epsilon)^2\right)
$$

只要单个模型比乱猜强哪怕一点点（$1 - 2\epsilon > 0$），随着 $T$ 增大，整体错误率就能被压到任意小。

## 2. 通过串行聚焦错分样本逐步压低整体偏差

上述推导依赖“基模型彼此独立”的理想假设，但在同一份数据上反复训练同样简单的模型，它们往往会在同一批难样本上反复犯同样的错。

**Boosting**（提升法）打破同质化的方式与 [[Bagging算法|Bagging]] 截然不同：它把训练排成**串行接力**——第 $t$ 轮模型练完后，故意把前面分错的难样本挑出来加倍重视，逼迫下一轮弱模型专门去攻克这些硬骨头；最后按每轮模型的准确度赋予不同话语权，加权叠加成强分类器：

$$
H(x) = \text{sign}\!\left(\sum_{t=1}^{T}\alpha_t h_t(x)\right)
$$

> [!eureka] Bagging 与 Boosting 的本质分工
> 对照 [[监督学习基本模式#2. 将模型与理论最优的差距分解为偏差、方差与优化误差|误差分解]]，两大集成路线恰好精准瞄准了两项不同的误差：
> - **Bagging**（并行独立 + 等权平均）：搭档**高方差、低偏差**模型（如深决策树），主攻**降方差**；
> - **Boosting**（串行纠错 + 加权累加）：搭档**高偏差、低方差**的简单模型（如决策树桩或浅树），主攻**降偏差**。

---

## 3. 在 AdaBoost 中用指数损失精确导出样本权重与模型权重

**AdaBoost**（Adaptive Boosting）是 Boosting 最经典的代表（记二分类标签 $y \in \{-1, +1\}$）。它看似包含三个启发式设计——如何衡量整体误差、每轮模型的权重 $\alpha_t$ 怎么算、下一轮样本权重 $D_{t+1}$ 怎么调——实际上全部都可以从同一个**指数损失函数**严格推导出来：

$$
L_{\text{exp}}(H) = \mathbb{E}_{(x, y)}\!\left[e^{-y H(x)}\right]
$$

![[ml-adaboost-loop.svg]]

### a. 指数损失的贝叶斯最优性

指数损失对错分样本（$yH(x) < 0$）施加指数级重罚，且光滑可微。对任意输入 $x$，令条件期望损失关于 $H(x)$ 的偏导为零：

$$
\frac{\partial}{\partial H(x)}\Big[e^{-H(x)} P(y=1\mid x) + e^{H(x)} P(y=-1\mid x)\Big] = 0
\implies H^*(x) = \frac{1}{2}\ln\frac{P(y=1\mid x)}{P(y=-1\mid x)}
$$

取符号后，$\text{sign}(H^*(x)) = 1$ 当且仅当 $P(y=1\mid x) > P(y=-1\mid x)$——与理论上的贝叶斯最优分类器完全一致，说明优化指数损失不会把方向带偏。

### b. 依据当前错误率确定模型话语权

在第 $t$ 轮，样本分布为 $D_t$，当前弱分类器 $h_t$ 的加权错误率为 $\epsilon_t = P_{x \sim D_t}(h_t(x) \neq y)$。为了挑选最优的模型权重 $\alpha_t$，最小化这一轮的加权指数损失：

$$
L_{\text{exp}}(\alpha_t h_t \mid D_t) = e^{-\alpha_t}(1 - \epsilon_t) + e^{\alpha_t}\epsilon_t
$$

对 $\alpha_t$ 求导并令导数为 $0$（$-e^{-\alpha_t}(1-\epsilon_t) + e^{\alpha_t}\epsilon_t = 0$），解得：

$$
\alpha_t = \frac{1}{2}\ln\!\left(\frac{1 - \epsilon_t}{\epsilon_t}\right)
$$

错误率 $\epsilon_t$ 越低，话语权 $\alpha_t$ 越大；若 $\epsilon_t = 0.5$（等同于乱猜），$\alpha_t$ 恰好退化为 $0$。

### c. 动态调整样本权重让下一轮专注难例

前 $t$ 轮已经拼出 $H_t(x) = \sum_{s=1}^{t}\alpha_s h_s(x)$，现在要加入下一个弱分类器 $h_{t+1}$ 使总指数损失最小。利用 $e^{-y H_t(x)} = e^{-y H_{t-1}(x)}\cdot e^{-\alpha_t y h_t(x)}$ 的递推结构，定义新的归一化样本分布：

$$
D_{t+1}(i) = \frac{D_t(i)\,\exp\!\big(-\alpha_t y^{(i)} h_t(x^{(i)})\big)}{Z_t}
$$

其中 $Z_t$ 为归一化常数，保证 $\sum_i D_{t+1}(i) = 1$。分对样本（$y^{(i)} h_t(x^{(i)}) = +1$）的权重乘以 $e^{-\alpha_t}$ 缩小，分错样本（$-1$）的权重乘以 $e^{+\alpha_t}$ 放大。把 $D_{t+1}$ 代回总损失的一阶展开后，下一轮弱分类器只需在更新后的分布 $D_{t+1}$ 上最小化最普通的加权 0–1 分类错误率即可。

```python title="Vanilla 实现"
import numpy as np

def fit_stump(X: np.ndarray, y: np.ndarray, weights: np.ndarray):
    """在样本权重下寻找最佳单层决策树桩（单特征 + 单阈值 + 方向）。"""
    best_err, best_stump = float("inf"), None
    _, d = X.shape
    for j in range(d):
        for thr in np.unique(X[:, j]):
            for polarity in (1, -1):
                pred = np.where(polarity * (X[:, j] - thr) >= 0, 1, -1)
                err = float(np.sum(weights[pred != y]))
                if err < best_err:
                    best_err, best_stump = err, (j, float(thr), polarity)
    return best_stump, best_err

def fit_adaboost(X: np.ndarray, y: np.ndarray, n_rounds: int = 20):
    """AdaBoost 二分类训练（标签 y ∈ {-1, +1}）。"""
    n = len(X)
    w = np.full(n, 1.0 / n)
    ensemble = []
    for _ in range(n_rounds):
        stump, err = fit_stump(X, y, w)
        err = np.clip(err, 1e-10, 1.0 - 1e-10)
        if err >= 0.5:
            break
        alpha = 0.5 * np.log((1.0 - err) / err)
        j, thr, pol = stump
        pred = np.where(pol * (X[:, j] - thr) >= 0, 1, -1)
        w *= np.exp(-alpha * y * pred)
        w /= w.sum()
        ensemble.append((alpha, stump))
    return ensemble
```

### d. AdaBoost 的优势与对噪声敏感的软肋

- **优势**：无需复杂调参、可灵活搭配任意弱学习器；即便训练错误率已降到 $0$，继续追加轮次仍能推大样本的分类间隔，因此相对不易过拟合。
- **软肋**：指数损失对错分样本施加指数级惩罚，一旦训练集混入标错的离群噪声点，它们的权重会被滚雪球般无限放大，最终把整组模型带偏。

---

## 4. 从样本调权到拟合残差的梯度提升思路

AdaBoost 把“纠错”绑定在了指数损失与样本重加权上，既难推广到回归任务，又对噪声点格外敏感。**梯度提升树**（GBDT, Gradient Boosted Decision Trees）把同一思想抽象到了更通用的层面：不再改动样本权重，而是让每一棵新树直接去拟合当前集成模型在任意可微损失 $L$ 下的**负梯度**。

当任务是均方误差回归时，损失对当前预测值 $F_{t-1}(x)$ 的负梯度恰好就是残差 $y - F_{t-1}(x)$——每一棵新树专门负责“把前面所有树合起来还没拟合完的剩余误差再吃掉一块”。换言之，GBDT 本质上是在**函数空间里做梯度下降**，搭配更抗噪的 Huber 损失或交叉熵损失，再结合二阶泰勒展开与正则化，就演化出了 XGBoost、LightGBM 等表格数据上的主力算法。
