---
title: 神经网络 (Neural Networks)
draft: "false"
tags:
  - 机器学习
  - 监督学习
  - 深度学习
aliases:
  - 神经网络
  - Neural Networks
  - 多层感知机
  - MLP
  - 反向传播
lang: zh
translationKey: ml-neural-networks
---

## 1. 从单个感知机的线性局限出发引入隐藏层

**感知机**（Perceptron）是神经网络最古老的基本单元：对输入特征做线性加权后，经由阶跃函数（现代常用光滑激活函数替代）输出 $0$ 或 $1$：

$$
y = \mathbb{I}\!\left(\sum_{i=1}^{n} w_i x_i + b > 0\right)
$$

单个感知机可以轻松实现 `AND`、`OR`、`NOT` 等基础布尔逻辑（例如对 `AND` 只需取 $w_1 = w_2 = 1,\, b = -1.5$）。但面对同样只有四个输入组合的**异或**（XOR）运算——相同输出 $0$、相异输出 $1$——单个感知机彻底束手无策：在二维平面上，正例 $(0,1),(1,0)$ 与负例 $(0,0),(1,1)$ 互处对角，不存在任何一条直线能把它们分开。

![[ml-perceptron-xor.svg]]

破局的办法极简却意义深远：**在输入与输出之间插入一层隐藏单元**。先用两个感知机分别算出 $h_1 = x_1 \lor x_2$（OR）与 $h_2 = \neg(x_1 \land x_2)$（NAND），再把 $(h_1, h_2)$ 当成新坐标送进输出层做一次 `AND`。经过隐藏层的非线性映射，原本对角分布的 $(0,1)$ 与 $(1,0)$ 被折叠到同一点 $(1,1)$，一条直线立刻就能切开——这正是多层神经网络的核心威力：**逐层重塑特征空间，把原本纠缠的数据掰成线性可分**。

---

## 2. 堆叠线性变换与非线性激活构成前馈神经网络

把上述“线性变换 + 非线性激活”的模块逐层串联成有向无环图，信息从输入 $x$ 单向流经多个隐藏层到达输出 $\hat{y}$，就构成了**前馈神经网络**（Feedforward Neural Network，又称多层感知机 MLP）：

$$
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = g\!\left(z^{(l)}\right)
$$

其中 $a^{(0)} = x$ 为原始输入，$a^{(L)} = \hat{y}$ 为最终输出。注意激活函数 $g$ 必须是非线性的——如果去掉 $g$，无论堆叠多少层，矩阵连乘 $W^{(L)}\cdots W^{(1)}x$ 依然塌缩成单个线性变换，完全失去多层结构的意义。

### a. 隐藏层激活函数与梯度消失隐患

![[ml-activations.svg]]

- **Sigmoid** $\sigma(z) = \frac{1}{1+e^{-z}}$ 与 **Tanh** $\tanh(z) = 2\sigma(2z)-1$：早期神经网络的经典选择。但当 $|z|$ 较大时，两条曲线两端都迅速趋于平坦、导数接近 $0$（饱和区）；在深层网络中，反向传回来的梯度每过一层就被乘以一个极小的导数，传到浅层几乎归零，导致底层权重根本学不动——即**梯度消失**。
- **ReLU 及其变体**：$g(z) = \max(0, z)$。在正半轴导数恒为 $1$，彻底避免了正向饱和，且计算极快，成为现代深度网络的默认激活函数。为避免负半轴导数恒为 $0$ 引发的“神经元死亡”，工程上也常给负半轴留一点微小斜率（Leaky ReLU：$\max(\alpha z, z)$，或令 $\alpha$ 可学习的 PReLU）。

### b. 适配不同任务的输出层与概率视角下的统一损失

经过最后一层隐藏表征 $h$ 后，只需按任务类型接上对应的输出单元与损失函数：

| 任务类型 | 输出单元 | 对应概率分布假设 | 负对数似然退化出的损失 |
| :--- | :--- | :--- | :--- |
| **回归** | 线性输出 $\hat{y} = W^T h + b$ | 高斯分布 $\mathcal{N}(\hat{y}, I)$ | 均方误差（$L_2$ 损失） |
| **二分类** | Sigmoid $\hat{y} = \sigma(w^T h + b)$ | 伯努利分布 | 二元交叉熵（Logistic 损失） |
| **多分类** | Softmax $\hat{y} = \text{softmax}(W^T h + b)$ | 类别分布 | 多分类交叉熵 $-\sum_{c=1}^{C} y_c \log \hat{y}_c$ |

> [!eureka] 绝大多数损失函数都来自同一个源头：负对数似然
> 表面上回归用 $L_2$/$L_1$、二分类用 Logistic、多分类用交叉熵，好像每种任务都要单独发明一个损失函数。实际上，除了 [[支持向量机 (Support Vector Machine, SVM)|SVM]] 的 Hinge Loss 外，它们全都是**最大似然估计**（最小化 $-\mathbb{E}[\log p_\theta(y \mid x)]$）在不同输出噪声分布假设下的自然推论——例如把回归的高斯噪声假设换成拉普拉斯分布，负对数似然就会直接退化为更抗离群点的 $L_1$ 损失（MAE）。

### c. 宽度保证近似能力而深度大幅节省参数

- **宽度视角（通用近似定理）**：只要隐藏层足够宽，哪怕只有**单个隐藏层**搭配非线性激活的前馈网络，理论上也能以任意精度逼近紧集上的任意连续函数。
- **深度视角（表征效率）**：单层逼近复杂函数往往需要指数级的神经元数量；通过增加深度把复杂函数拆成逐级复用的简单子函数，往往能用少得多的参数达到同等表达力。

---

## 3. 借助链式法则与反向传播高效计算全部参数梯度

神经网络的参数量动辄成千上万，而且损失函数是所有层权重层层嵌套的复合函数。如果对每个参数单独做数值扰动求导，计算开销将无法承受。**反向传播**（Backpropagation, BP）算法利用微积分的**链式法则**，把所有层的梯度计算压缩成“一次前向 + 一次反向”的两次扫描：

![[ml-mlp-backprop.svg]]

1. **前向传播**：从输入到输出逐层算出 $z^{(l)}$ 与 $a^{(l)}$，并把它们缓存下来，最后得到损失 $L(\hat{y}, y)$。
2. **反向传播**：定义第 $l$ 层的局部误差信号 $\delta^{(l)} = \frac{\partial L}{\partial z^{(l)}}$，从输出层开始往回递推：
   - 输出层误差：
     $$
     \delta^{(L)} = \frac{\partial L}{\partial a^{(L)}} \odot g'\!\left(z^{(L)}\right)
     $$
   - 隐藏层误差（将后一层误差按权重转置回传，再乘本层激活导数）：
     $$
     \delta^{(l)} = \left(W^{(l+1)T} \delta^{(l+1)}\right) \odot g'\!\left(z^{(l)}\right)
     $$
   - 拿到每层 $\delta^{(l)}$ 后，顺手即可算出该层参数的全部梯度（复用了前向缓存的 $a^{(l-1)}$）：
     $$
     \frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} a^{(l-1)T}, \qquad
     \frac{\partial L}{\partial b^{(l)}} = \delta^{(l)}
     $$

```python title="Vanilla 实现"
import numpy as np

def train_two_layer_mlp(
    X: np.ndarray, y: np.ndarray, hidden: int = 16, lr: float = 0.1, steps: int = 1000, seed: int = 0
):
    """两层 ReLU + Sigmoid 神经网络（二分类交叉熵，完整前向与反向传播）。"""
    rng = np.random.default_rng(seed)
    m, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    b2 = np.zeros(1)
    y_col = y.reshape(-1, 1)

    for _ in range(steps):
        # 1. 前向传播（缓存 z1, a1 供反向复用）
        z1 = X @ W1 + b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ W2 + b2
        y_hat = 1.0 / (1.0 + np.exp(-np.clip(z2, -500.0, 500.0)))

        # 2. 反向传播（二元交叉熵 + Sigmoid 的输出层误差简化为 y_hat - y）
        dz2 = (y_hat - y_col) / m
        dW2, db2 = a1.T @ dz2, dz2.sum(axis=0)

        dz1 = (dz2 @ W2.T) * (z1 > 0)
        dW1, db1 = X.T @ dz1, dz1.sum(axis=0)

        # 3. 梯度下降更新
        W2 -= lr * dW2; b2 -= lr * db2
        W1 -= lr * dW1; b1 -= lr * db1

    return W1, b1, W2, b2
```

---

## 附录 训练深层网络的正则化与优化器演进

### a. 抑制过拟合的常用正则化手段

- **参数惩罚**：在损失中加入 $L_2$ 权重衰减 $\frac{\lambda}{2}\|W\|_2^2$ 或 $L_1$ 稀疏惩罚 $\lambda\|W\|_1$。
- **早停**（Early Stopping）：训练时持续监控验证集损失，一旦验证集误差开始回升就停止并回滚到最佳检查点。
- **Dropout**：训练每步以一定概率随机将部分隐藏单元置零，迫使网络不能过度依赖某条单一通路，效果近似隐式集成大量共享权重的子网络。

### b. 从 SGD 到 Adam 的优化器演进脉络

算出梯度只是第一步，怎么迈步更新参数决定了收敛速度与稳定性。主流优化器的演进围绕两个痛点展开——**梯度方向来回震荡**，以及**不同维度参数尺度悬殊**：

1. **小批量随机梯度下降**（SGD）：每次只抽一个小批量 $S$ 估计梯度 $g_t$ 并沿负梯度更新 $\theta \leftarrow \theta - \eta g_t$，快但易在窄峡谷地形里剧烈震荡。
2. **动量法**（SGD with Momentum）：维护历史梯度的指数滑动平均 $v_t = \beta v_{t-1} + g_t$，再按 $\theta \leftarrow \theta - \eta v_t$ 更新。一致方向的梯度互相叠加加速，反复反转的震荡相互抵消。
3. **自适应学习率**（AdaGrad → RMSProp）：逐维累计梯度平方 $r_t$，并按 $\frac{\eta}{\sqrt{r_t} + \delta} \odot g_t$ 缩放步长——稀疏特征步子大、频繁更新的特征步子小。AdaGrad 无限累加 $r_t$ 会导致后期学习率衰减至停滞；**RMSProp** 改用指数滑动平均 $r_t = \rho r_{t-1} + (1-\rho) g_t \odot g_t$ 解决了这一问题。
4. **Adam**：将 **Momentum（一阶动量 $s_t$）** 与 **RMSProp（二阶缩放 $r_t$）** 合二为一，并补上训练初期的零偏置修正，成为深度网络最通用的默认优化器：
   $$
   s_t = \beta_1 s_{t-1} + (1 - \beta_1) g_t, \qquad
   r_t = \beta_2 r_{t-1} + (1 - \beta_2) g_t \odot g_t
   $$
   $$
   \hat{s}_t = \frac{s_t}{1 - \beta_1^t}, \qquad
   \hat{r}_t = \frac{r_t}{1 - \beta_2^t}, \qquad
   \theta \leftarrow \theta - \frac{\eta}{\sqrt{\hat{r}_t} + \delta} \odot \hat{s}_t
   $$
