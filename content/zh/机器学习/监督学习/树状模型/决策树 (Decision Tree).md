---
title: 决策树 (Decision Tree)
draft: "false"
tags:
  - 机器学习
  - 监督学习
  - 树状模型
aliases:
  - 决策树
  - Decision Tree
  - 随机森林
lang: zh
translationKey: ml-decision-tree
---

## 1. 用一连串条件问答将特征空间切分为纯净区域

许多现实数据的判断天然像一套流程图：先看某项属性是否满足条件，再根据结果继续追问下一项属性，直到得出结论。**决策树**（Decision Tree）正是把分类过程组织成一棵自顶向下的树——每个内部节点对应一次特征提问，每条分支对应一个取值结果，每个叶节点给出最终类别。

![[ml-decision-tree-split.svg]]

构建一棵决策树遵循简洁的递归过程：
1. 从当前样本集 $\mathcal{D}$ 出发，按某种纯度指标选出最佳分裂属性 $A^*$；
2. 按 $A^*$ 的取值将 $\mathcal{D}$ 拆分为若干子集，每个子集长出一根分支；
3. 对每个分支递归重复上述步骤，直到子集里所有样本都属于同一类别，或已无可用属性（此时取子集里占比最高的类别作为叶节点）。

> [!eureka] 树状问答的几何本质：轴对齐矩形切分
> 从几何视角看，每次按单个特征阈值分裂，都等价于画一条**垂直于坐标轴的直线**把特征空间切开（如上图右侧）。这直接带来了决策树的一对天生特质：
> - **不需要特征缩放**：单调缩放特征不会改变排序与切分点位置；
> - **不擅长拟合斜线边界**：面对一条简单的斜向直线，决策树只能用大量阶梯状折线去近似。

```python title="Vanilla 实现"
from collections import Counter
import numpy as np

def gini(y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    counts = Counter(y)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())

def build_tree(X: np.ndarray, y: np.ndarray, max_depth: int = 4, depth: int = 0) -> dict:
    """基于基尼系数的极简二分分类树（CART 思路）。"""
    majority = Counter(y).most_common(1)[0][0]
    if depth >= max_depth or len(set(y)) <= 1:
        return {"leaf": majority}

    best_score, best_feat, best_thr = float("inf"), None, None
    n, d = X.shape
    for j in range(d):
        vals = np.unique(X[:, j])
        for thr in (vals[:-1] + vals[1:]) / 2.0:
            left = X[:, j] <= thr
            score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / n
            if score < best_score:
                best_score, best_feat, best_thr = score, j, float(thr)

    if best_feat is None:
        return {"leaf": majority}
    mask = X[:, best_feat] <= best_thr
    return {
        "feat": best_feat,
        "thr": best_thr,
        "left": build_tree(X[mask], y[mask], max_depth, depth + 1),
        "right": build_tree(X[~mask], y[~mask], max_depth, depth + 1),
    }
```

---

## 2. 通过信息增益或基尼系数挑选每一层的最佳分裂属性

递归建树的核心在于每一步如何评价“哪个属性切得最好”。直觉很明确：**分裂之后，各个子节点里的样本类别越纯净越好**。衡量一个集合有多“混杂”，最经典的有信息论和概率论两条标尺。

### a. 从熵的下降量出发定义信息增益与信息增益率

对于包含 $K$ 个类别的样本集 $\mathcal{D}$（第 $k$ 类占比为 $p_k$），**信息熵**（Entropy）衡量其类别分布的不确定性：

$$
H(\mathcal{D}) = -\sum_{k=1}^{K} p_k \log_2 p_k
$$

集合越纯净，熵越接近 $0$；各类别均分时熵达到最大。用属性 $A$ 将 $\mathcal{D}$ 拆成若干子集 $\mathcal{D}_{|A=a}$ 后，各子集熵的加权平均称为**条件熵** $H(\mathcal{D} \mid A)$，分裂前后不确定性的净减少量就是**信息增益**（Information Gain，ID3 算法采用的准则）：

$$
IG(\mathcal{D}, A) = H(\mathcal{D}) - \sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} H(\mathcal{D}_{|A=a})
$$

单纯挑信息增益最大的属性有一个隐藏陷阱：如果某个属性取值极多（极端例子是“样本编号”），按它拆分会把每条样本单独分进一个叶节点，子集熵瞬间降为 $0$，信息增益拿到满分，却对新数据毫无泛化能力。

为了抵消这种对多取值属性的偏爱，C4.5 算法用属性自身取值的分散程度——**固有值**（Intrinsic Value）——对信息增益做归一化，得到**信息增益率**（Gain Ratio）：

$$
GR(\mathcal{D}, A) = \frac{IG(\mathcal{D}, A)}{IV(\mathcal{D}, A)}, \qquad
IV(\mathcal{D}, A) = -\sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} \log_2 \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|}
$$

属性取值越多，$IV(\mathcal{D}, A)$ 越大，分母就会自动拉低它的得分。

> [!eureka] 信息增益就是信息论里的互信息
> 比较定义式会发现，信息增益 $IG(\mathcal{D}, A) = H(Y) - H(Y \mid A)$ 严格等于标签 $Y$ 与特征 $A$ 之间的**互信息** $I(Y; A)$——本质上就是在问：“知道了特征 $A$ 的取值后，关于标签 $Y$ 省掉了多少比特的不确定性？”

### b. 用样本混杂概率衡量的基尼系数

CART 算法采用了更轻量的纯度指标——**基尼系数**（Gini Impurity），它的直观含义是从集合里随机抽取两条样本，两者恰好属于不同类别的概率：

$$
\text{Gini}(\mathcal{D}) = \sum_{k=1}^{K} p_k (1 - p_k) = 1 - \sum_{k=1}^{K} p_k^2
$$

按属性 $A$ 拆分后的加权基尼系数越小，说明子节点整体越纯净：

$$
\text{Gini}(\mathcal{D}, A) = \sum_{a \in \text{val}(A)} \frac{|\mathcal{D}_{|A=a}|}{|\mathcal{D}|} \text{Gini}(\mathcal{D}_{|A=a})
$$

由于省去了对数运算，基尼系数计算更快，实际效果与信息熵几乎相当，也成为了现代树模型的主流分裂准则。

---

## 3. 靠预剪枝与后剪枝遏制树深度膨胀带来的过拟合

如果不加限制地一直分裂下去，决策树最终会把训练集里的每一个噪点都单独切进一个叶节点——训练误差降到 $0$，在测试集上却严重过拟合。控制决策树复杂度的经典手段是**剪枝**（Pruning），分为两条路线：

- **预剪枝**（Pre-pruning）：在建树过程中提前刹车。每准备拆分一个节点前，先用验证集检验拆分后准确率是否提升（或直接限制最大深度、叶节点最少样本数）；若无收益则停止生长。优点是训练快，缺点是目光短浅——某些分裂单看当前无收益，但结合下一层分裂才能发挥作用，容易过早停下导致欠拟合。
- **后剪枝**（Post-pruning）：先长出一棵完整的大树，再自底向上考察每个内部节点，尝试把它整棵子树缩回一个叶节点；只要验证集表现不降反升，就保留裁剪。后剪枝欠拟合风险小、泛化通常更好，代价是需要先建完大树，训练耗时更长。

---

## 4. 从单棵高方差决策树走向随机森林

即使经过剪枝，单棵决策树依然有一个显著弱点：**对训练数据的微小扰动极其敏感**。仅仅增删几条样本，就可能改变根节点的最佳分裂属性，导致整棵树的结构面目全非——用 [[监督学习基本模式#2. 将模型与理论最优的差距分解为偏差、方差与优化误差|误差分解]] 的语言来说，深决策树属于典型的**低偏差、高方差**模型。

顺着“用群体平均抵消个体方差”的思路，同时对样本与特征做随机采样，独立训练几十上百棵决策树再投票汇总，就诞生了实战中极为稳健的**随机森林**（Random Forest）——这正是下一篇 [[Bagging算法|Bagging 算法]] 的核心思想。

---

## 附录 处理连续属性与缺失值的经典做法

### a. 连续属性的二分阈值搜索

当属性 $A$ 取值为连续实数时，将观测值从小到大排序为 $a^{(1)} < \dots < a^{(m)}$，取每对相邻观测值的中点作为候选切分阈值：

$$
T_A = \left\{ \frac{a^{(i)} + a^{(i+1)}}{2} \;\middle|\; 1 \le i \le m - 1 \right\}
$$

遍历所有候选阈值 $t \in T_A$，挑出令二分信息增益（或基尼系数下降量）最大的阈值作为切分点：

$$
IG(\mathcal{D}, A) = \max_{t \in T_A} \left\{ H(\mathcal{D}) - \frac{|\mathcal{D}_{|A \ge t}|}{|\mathcal{D}|} H(\mathcal{D}_{|A \ge t}) - \frac{|\mathcal{D}_{|A < t}|}{|\mathcal{D}|} H(\mathcal{D}_{|A < t}) \right\}
$$

### b. 按权重比例分摊缺失属性样本

面对部分样本在属性 $A$ 上缺失值的情形，记未缺失样本子集为 $\tilde{\mathcal{D}}$，每条样本自带权重 $w_x$（初始均为 $1$）：

1. **评估分裂收益时打折**：记未缺失样本权重占总权重的比例为 $\rho = \frac{\sum_{x \in \tilde{\mathcal{D}}} w_x}{\sum_{x \in \mathcal{D}} w_x}$，在 $\tilde{\mathcal{D}}$ 上按权重比例计算信息增益后乘以 $\rho$，即 $IG(\mathcal{D}, A) = \rho \cdot IG(\tilde{\mathcal{D}}, A)$，避免缺失严重的属性占便宜。
2. **划分分支时按分布拆分权重**：在未缺失样本 $\tilde{\mathcal{D}}$ 中，统计属性 $A$ 取值 $a$ 的权重占比 $\tilde{r}_a$。未缺失样本按原权重直接进入对应分支；缺失样本则同时进入所有分支，但在分支 $a$ 里的权重按 $\tilde{r}_a \cdot w_x$ 等比例折算。
