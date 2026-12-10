---
title: Bagging算法
draft: "false"
tags:
  - 机器学习
  - 监督学习
  - 集成模型
aliases:
  - Bagging
  - Bagging算法
  - 随机森林
lang: zh
translationKey: ml-bagging
---

## 1. 单模型预测不稳定时如何用群体投票抵消方差

在 [[决策树 (Decision Tree)|决策树]] 等灵活的非线性模型中，一个常见现象是：稍微换掉一小批训练样本，学出的模型预测就会剧烈抖动（高方差）。如果把多个独立训练的模型结果取平均，各自受样本噪声带偏的方向往往互不相同，正负偏差就会相互抵消。

这个直觉可以用一个简洁的方差公式刻画：假设 $T$ 个基模型的单模型方差均为 $\sigma^2$，任意两个模型预测之间的平均相关系数为 $\rho \in [0, 1]$，那么它们等权平均后的整体方差为：

$$
\text{Var}\!\left(\frac{1}{T}\sum_{t=1}^{T} h_t(x)\right) = \rho \sigma^2 + \frac{1 - \rho}{T}\sigma^2
$$

当模型彼此完全独立（$\rho = 0$）时，集成方差直接缩为原来的 $\frac{1}{T}$；即便存在相关性，只要模型足够多、相关性足够低，方差也会显著下降，而单模型原本的偏差基本保持不变。**Bagging**（Bootstrap Aggregating）正是把这一统计性质落成算法的经典集成框架。

![[ml-bagging-vs-boosting.svg]]

---

## 2. 通过自助采样并行训练多个有差异的基模型

要让多个基模型“各有不同”，最直接的办法是在多份彼此独立的数据集上分别训练；但现实里我们通常只有一份有限的训练集 $D$。Bagging 的解法是借助自助采样人为制造出 $T$ 份略有差异的训练集，并行训练 $T$ 个基模型后再合并预测。

### a. 有放回的 Bootstrap 采样与天然的包外验证

从大小为 $n$ 的原始数据集 $D$ 中，每次随机抽取一条样本放进新集合，再把原样本**放回** $D$；重复 $n$ 次得到一个规模仍为 $n$ 的自助样本集 $D_t$。重复该过程 $T$ 轮，就在 $D_1, \dots, D_T$ 上并行训练出 $T$ 个基模型 $h_1, \dots, h_T$。

由 [[监督学习基本模式#3. 用独立验证集划分并挑选泛化最好的模型|自助法的采样性质]] 可知，每份 $D_t$ 平均只会覆盖原始样本的约 $63.2\%$，剩下约 $36.8\%$ 未被抽中的样本天然成了免费的验证集。把所有**训练时没见过样本 $x$** 的基模型挑出来对 $x$ 投票，得到包外预测 $H^{\text{oob}}(x)$：

$$
H^{\text{oob}}(x) = \arg\max_{y \in \mathcal{Y}} \sum_{t=1}^{T} \mathbb{I}\big(h_t(x) = y\big)\cdot \mathbb{I}\big(x \notin D_t\big)
$$

统计全集上包外预测出错的比例，就是**包外误差**（Out-of-Bag Error）：

$$
\epsilon^{\text{oob}} = \frac{1}{|D|} \sum_{(x, y) \in D} \mathbb{I}\big(H^{\text{oob}}(x) \neq y\big)
$$

无需额外切分验证集，就能在训练的同时无偏地估计集成模型的泛化表现。

### b. 回归平均、分类投票与 Stacking 集成策略

训练完 $T$ 个基模型后，按任务类型采用不同的聚合方式：

- **回归任务（平均法）**：取简单平均 $H(x) = \frac{1}{T}\sum_{t=1}^{T} h_t(x)$，或按各模型在验证集上的表现赋予归一化权重 $w_t$（满足 $w_t \ge 0$ 且 $\sum_{t=1}^T w_t = 1$）做加权平均 $H(x) = \sum_{t=1}^{T} w_t h_t(x)$。
- **分类任务（投票法）**：**硬投票**直接统计各模型预测类别的得票数，多数胜出；**软投票**先平均各模型输出的类别概率，再取概率最高的类别，通常比硬投票更平滑稳健。
- **进阶扩展（Stacking）**：把所有初级模型的输出当作新特征，再额外训练一个“元学习器”来决定如何组合它们。为防止元学习器直接背诵初级模型在训练集上的过拟合结果，通常需要借助 K 折交叉验证生成折外预测来训练元学习器。

```python title="Vanilla 实现"
from collections import Counter
import numpy as np

def fit_bagging(X: np.ndarray, y: np.ndarray, base_learner, n_estimators: int = 20, seed: int = 0):
    """通用 Bagging 训练，同时返回包外（OOB）准确率估计。"""
    rng = np.random.default_rng(seed)
    n = len(X)
    models = []
    oob_votes = [[] for _ in range(n)]

    for _ in range(n_estimators):
        idx = rng.integers(0, n, size=n)
        model = base_learner()
        model.fit(X[idx], y[idx])
        models.append(model)

        in_bag = set(idx.tolist())
        oob_idx = [i for i in range(n) if i not in in_bag]
        if oob_idx:
            preds = model.predict(X[oob_idx])
            for i, p in zip(oob_idx, preds):
                oob_votes[i].append(p)

    valid = [i for i in range(n) if oob_votes[i]]
    oob_acc = np.mean([Counter(oob_votes[i]).most_common(1)[0][0] == y[i] for i in valid])
    return models, float(oob_acc)
```

---

## 3. 在随机森林中进一步随机化特征以削弱树间相关性

回头看第一节的方差公式 $\rho \sigma^2 + \frac{1-\rho}{T}\sigma^2$：只要样本里存在一两个区分度极强的特征，即使每棵决策树都在不同的 Bootstrap 样本上训练，它们在根节点仍然会不约而同地挑中同一个强特征分裂——结果长出来的树大同小异，模型间的相关性 $\rho$ 居高不下，再多加树也压不低 $\rho\sigma^2$ 这块底噪。

**随机森林**（Random Forest）在 Bagging 的样本随机化之上，只多加了一步极其巧妙的改动：**每当决策树准备分裂一个节点时，先从全部 $d$ 个特征里随机抽出一个小候选子集（分类任务常取 $\sqrt{d}$ 个），只在这个子集里挑最佳分裂属性。**

强特征不再每次都有机会登场，其他弱一些但互补的特征获得了表达空间，树与树之间的相关性 $\rho$ 被大幅压低，集成方差也随之跌破普通 Bagging 的下限。

> [!eureka] Bagging 天生偏爱高方差的深树
> 线性回归、逻辑回归等简单模型本身方差就很小、主要短板在于偏差；对它们做 Bagging 既降不了多少方差，也无法降低偏差，收益微乎其微。Bagging 的最佳搭档恰恰是**高方差、低偏差**的不稳定模型（如不剪枝的深决策树）——单棵树负责把偏差压低，群体平均负责把方差抹平。
