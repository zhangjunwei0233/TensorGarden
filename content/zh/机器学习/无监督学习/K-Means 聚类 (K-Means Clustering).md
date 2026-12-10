---
title: K-Means 聚类 (K-Means Clustering)
draft: "false"
tags:
  - 机器学习
  - 无监督学习
  - 聚类
aliases:
  - K-Means
  - K-Means 聚类
  - K-Means Clustering
lang: zh
translationKey: ml-kmeans
---

## 1. 无标签场景下用簇内平方距离定义紧凑分组

面对一批没有任何类别标签的样本 $\{x^{(1)}, \dots, x^{(m)}\}$，如果想把它们自动分成 $K$ 个群组（簇），最核心的问题是先给“分得好不好”定一把数学尺子。

直觉上，一个好的聚类应该让**同一簇里的样本彼此尽量挨得近**。如果给第 $j$ 个簇选一个代表点（质心）$\mu_j$，并记录每个样本 $x^{(i)}$ 所属的簇编号 $c^{(i)} \in \{1, \dots, K\}$，就可以把“所有样本到各自所属质心的平均平方距离”作为目标函数——称为**失真函数**（Distortion / 簇内平方和）：

$$
J(c, \mu) = \frac{1}{m}\sum_{i=1}^{m}\left\|x^{(i)} - \mu_{c^{(i)}}\right\|_2^2
$$

$J$ 越小，说明各个簇内部越紧凑。但直接同时枚举最优的样本归属 $c$ 和最优的质心位置 $\mu$ 是一个组合爆炸的 NP 难问题，样本量稍大就无法暴力求解。

## 2. 在样本分配与质心更新之间交替迭代逼近目标

既然无法一步同时解出 $c$ 和 $\mu$，**K-Means** 采用了一个经典的拆解策略：**每次只锁住其中一组变量，求另一组变量的闭式最优解，然后在两步之间交替循环**：

![[ml-kmeans-loop.svg]]

1. **样本分配步**（锁住质心 $\mu$，优化归属 $c$）：把每个样本划给离它欧氏距离最近的那个质心：
   $$
   c^{(i)} = \arg\min_{j \in \{1,\dots,K\}} \left\|x^{(i)} - \mu_j\right\|_2^2
   $$
2. **质心更新步**（锁住归属 $c$，优化质心 $\mu$）：把每个质心挪到当前归入该簇的所有样本的算术平均位置（令 $S_j = \{i \mid c^{(i)} = j\}$）：
   $$
   \mu_j = \frac{1}{|S_j|}\sum_{i \in S_j} x^{(i)}
   $$

> [!eureka] 交替迭代为何必然收敛：坐标下降与 EM 的硬分配特例
> 失真函数 $J(c, \mu)$ 有明确的下界 $0$，而分配步（选最近质心）和更新步（均值最小化平方和）每执行一次，都严格保证 $J$ **单调不增**。由于有限个样本的分组方案总数有限，算法必然在有限步内停止——本质上这就是分块**坐标下降**，也是高斯混合模型（GMM）中期望最大化（EM）算法把“软概率归属”换成“硬 0–1 归属”后的特例。

```python title="Vanilla 实现"
import numpy as np

def kmeans(X: np.ndarray, k: int, max_iters: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """基于随机样本初始化的 K-Means 聚类，返回 (簇编号 labels, 质心 centroids)。"""
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()

    for _ in range(max_iters):
        # 1. 样本分配：计算到各质心的平方距离并取最近者
        dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)

        # 2. 质心更新：对每个非空簇求样本均值
        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    return labels, centroids
```

---

## 3. 应对局部最优与确定聚类数 K 的实践策略

虽然 K-Means 保证收敛，但目标函数 $J(c, \mu)$ 是非凸的——收敛终点可能是某个糟糕的**局部最优**（例如两个质心挤进同一个天然簇里，而另一个质心横跨了两个簇），而且算法要求预先指定聚类数 $K$。

### a. 通过多次初始化与 K-Means++ 避开糟糕起点

- **多次随机重启**：从原始样本中随机挑选 $K$ 个点作为初始质心，独立跑几十次 K-Means，最后保留失真函数 $J$ 最小的那一次结果。
- **K-Means++ 初始化**：先随机挑第 $1$ 个质心，随后每挑下一个新质心时，按样本到“已有最近质心”的距离平方 $D(x)^2$ 作为概率权重抽样——距离越远的点越容易被选为新质心，让初始质心天然分散开来，大幅降低陷入局部最优的概率。

### b. 借助肘部法则与轮廓系数权衡聚类数 K

增大 $K$ 总能让失真 $J$ 单调下降（极端情况下 $K = m$ 时每个点自成一簇，$J = 0$），因此不能单纯挑 $J$ 最小的 $K$。

![[ml-kmeans-elbow.svg]]

- **肘部法则**（Elbow Method）：画出 $J$ 随 $K$ 变化的折线，寻找斜率由陡峭突然变平缓的“肘部”拐点——在此之后再增加簇数，紧凑度的边际收益急剧缩小。
- **轮廓系数**（Silhouette Score）：当肘部不够明显时，同时衡量每个样本“离本簇多近”与“离最近邻簇多远”，综合得分越接近 $1$，说明簇内越紧、簇间越分明；实际业务中也常直接结合下游场景需求确定 $K$。

---

## 4. 球形簇假设与对离群点敏感的边界局限

K-Means 简洁高效，但它的数学目标隐含了三条几何前提，一旦数据违背它们就会失效：

- **隐含凸球形簇假设**：分配步只按欧氏距离找最近质心，因此簇与簇之间的分界必然是直线（Voronoi 多边形）。面对同心圆、双月牙等非凸流形结构时，K-Means 会直接从中间硬劈开（见上图右侧）；这类结构需要借助基于图的谱聚类或基于密度的 DBSCAN。
- **对特征尺度与离群点敏感**：欧氏距离会被数值量纲大的特征主导，聚类前通常需先做特征标准化；此外，平方误差会让少数极端离群点把质心严重拉偏（此时可改用取中位数的 K-Medoids）。
