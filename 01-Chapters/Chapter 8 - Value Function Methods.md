---
title: 第 8 章 · 值函数方法 Value Function Methods
chapter: 8
tags: [chapter, function-approximation, td-linear, lstd, dqn, deep-rl, replay-buffer, target-network]
---

# 第 8 章 · 值函数方法

> 本章是 RL 的**重大跨越**：从 **表格 (tabular)** 跨到 **函数 (function approximation, FA)**——处理大 / 连续状态空间，并把人工神经网络引入 RL。

## 8.0 本章在书中的位置
- 横轴：仍是 *without model*（从 Ch 5 起）
- 纵轴：**from tabular → to function representation**（本章是函数表示的第一站）

后续 Ch 9, 10 把策略也函数化。

## 8.1 价值表示：从表格到函数

### 表格 vs 函数

| | **表格 (Tabular)** | **函数 (FA)** |
| --- | --- | --- |
| 存储 | $n = \|\mathcal S\|$ 个值 | 参数 $\mathbf w \in \mathbb R^m$，$m \ll n$ |
| 更新 | 索引 $s$ 直接改 | 梯度更新 $\mathbf w$ |
| 影响范围 | 仅 $s$ 自身 | **多个状态** $\to$ **泛化** |
| 适用 | 小、离散状态空间 | 大、连续状态空间 |
| 精度 | 精确 | 有近似误差 |

> 💡 **核心差异**：表格更新某 $s$ **不影响**其它 $s$；FA 更新 $\mathbf w$ → 多个状态值都变 → **泛化能力**。这是 FA 的**优点**也是**风险**（错误也会传染）。

### 1D 直线动机示例

考虑状态 $s = 1, 2, \dots, n$，希望用 $\hat v(s, \mathbf w) = a\,s + b$ 拟合真实状态值。
表示 $\mathbf w = [a, b]^T$，特征 $\phi(s) = [s, 1]^T$：
$$\hat v(s, \mathbf w) = \phi^T(s)\,\mathbf w$$

只需 **2 个参数**就刻画了 $n$ 个状态——这是 FA 的**压缩**作用。代价：只能表示直线，若真值非线性则有误差。

### 线性函数近似 (Linear FA)

$$\hat v(s, \mathbf w) = \phi^T(s)\,\mathbf w$$

- **关于 $\mathbf w$ 线性**（重要：梯度简单 $\nabla_{\mathbf w} \hat v = \phi(s)$）
- **关于 $s$ 可非线性**（通过非线性特征 $\phi$ 引入）

**提升表达力**：用更高阶或更丰富的特征
- 多项式：$\phi(s) = [s^2, s, 1]^T$，$[s^3, s^2, s, 1]^T$
- Fourier：$\phi(s) = [\cos(\pi k s)]_{k=0,\dots,q}$
- 神经网络：$\hat v(s, \mathbf w) = $ NN $(s; \mathbf w)$ —— 非线性 FA

> ⚠️ **特征向量选择是难点**——需任务先验知识。通用解决方案：**用神经网络作非线性近似**——让模型自己学特征。

### 经典最小二乘解（若知 $v_\pi$）

设 $\Phi = [\phi(s_1) \cdots \phi(s_n)]^T \in \mathbb R^{n\times m}$。
$$J_1(\mathbf w) = \|\Phi \mathbf w - \mathbf v_\pi\|^2$$
$$\mathbf w^* = (\Phi^T \Phi)^{-1} \Phi^T \mathbf v_\pi$$

但 $\mathbf v_\pi$ 未知——RL 的目标正是估计它。下面引入需要 $\mathbf v_\pi$ 的目标函数被 TD-Linear "巧妙绕开"的过程。

## 8.2 基于函数近似的 TD 学习（状态值）

### 8.2.1 目标函数

$$J(\mathbf w) = \mathbb E\bigl[(v_\pi(S) - \hat v(S, \mathbf w))^2\bigr]$$

**$S$ 的分布**有多种选择：
- **均匀分布**：把所有状态等同对待——但某些状态根本访问不到，不合理
- **平稳分布 $d_\pi(s)$**（**本章采用**）：长期跟随策略 $\pi$ 后访问 $s$ 的极限概率

$$J(\mathbf w) = \sum_s d_\pi(s)(v_\pi(s) - \hat v(s, \mathbf w))^2 = \|\hat{\mathbf v}(\mathbf w) - \mathbf v_\pi\|_D^2$$

其中 $D = \text{diag}(d_\pi)$，$\|\mathbf x\|_D^2 = \mathbf x^T D \mathbf x = \sum_s d_\pi(s) x_s^2$（**加权 norm**）。

### 平稳分布 (Box 8.1)

设 $\mathbf d_k$ 为时刻 $k$ 的状态分布。
$$\mathbf d_k^T = \mathbf d_0^T P_\pi^k$$
$[P_\pi^k]_{ij}$ = 从 $s_i$ 经 $k$ 步到 $s_j$ 的概率。

若 $\mathbf d_k \to \mathbf d_\pi$ 极限存在，则 $\mathbf d_\pi$ 满足
$$\boxed{\mathbf d_\pi^T = \mathbf d_\pi^T P_\pi}$$
$\Rightarrow \mathbf d_\pi$ 是 $P_\pi^T$ 对应特征值 1 的右特征向量（即 $P_\pi$ 的左特征向量）。

**存在唯一**需要 Markov 过程 **regular**（不可约 + 非周期）：$\exists k$ 使 $P_\pi^k > 0$（每元素严格正）。$\varepsilon$-greedy 等探索性策略**自动**保证 regular。
- 与 $\mathbf d_0$ 无关（与初始分布无关）
- 表示"长期访问频率"——直观且自然的加权

### 8.2.2 优化算法（梯度下降）

**期望梯度**：
$$\nabla_{\mathbf w} J = -2\mathbb E[(v_\pi(S) - \hat v(S, \mathbf w))\nabla_{\mathbf w}\hat v(S, \mathbf w)]$$

**GD**：
$$\mathbf w_{k+1} = \mathbf w_k + 2\alpha_k \mathbb E[(v_\pi(S) - \hat v(S, \mathbf w_k))\nabla_{\mathbf w}\hat v(S, \mathbf w_k)]$$

**SGD**（单样本替期望）：
$$\mathbf w_{t+1} = \mathbf w_t + \alpha_t (v_\pi(s_t) - \hat v(s_t, \mathbf w_t))\nabla_{\mathbf w}\hat v(s_t, \mathbf w_t)$$

但 $v_\pi(s_t)$ **未知**！两种近似策略：

#### MC with FA
用采样回报 $g_t$ 替代：
$$\mathbf w_{t+1} = \mathbf w_t + \alpha_t (g_t - \hat v(s_t, \mathbf w_t))\nabla_{\mathbf w}\hat v(s_t, \mathbf w_t)$$
需等 episode 结束。

#### **TD with FA**（本章重点）
用 bootstrap：$r_{t+1} + \gamma \hat v(s_{t+1}, \mathbf w_t)$ 替代 $v_\pi(s_t)$：

$$\boxed{\mathbf w_{t+1} = \mathbf w_t + \alpha_t [r_{t+1} + \gamma \hat v(s_{t+1}, \mathbf w_t) - \hat v(s_t, \mathbf w_t)]\,\nabla_{\mathbf w}\hat v(s_t, \mathbf w_t)}$$

**伪代码（TD with FA, on-policy）**：
```
Input: π, γ, α, feature extractor φ(s) (or NN architecture)
Initialize: w_0 ← 0 (or random)

For each episode:
    s_0 ← initial state
    For t = 0, 1, 2, ...:
        a_t ← π(·|s_t)
        Observe r_{t+1}, s_{t+1}

        # TD error (with FA)
        δ_t = r_{t+1} + γ v̂(s_{t+1}, w_t) - v̂(s_t, w_t)

        # SGD update
        w_{t+1} ← w_t + α · δ_t · ∇_w v̂(s_t, w_t)

        s_t ← s_{t+1}
```

### 8.2.3 函数选择

**线性版 (TD-Linear)**：$\hat v(s, \mathbf w) = \phi^T(s)\mathbf w$，$\nabla_{\mathbf w}\hat v = \phi(s)$。
$$\mathbf w_{t+1} = \mathbf w_t + \alpha_t [r_{t+1} + \gamma \phi^T(s_{t+1})\mathbf w_t - \phi^T(s_t)\mathbf w_t]\,\phi(s_t)$$

> 💡 **表格 TD 是 TD-Linear 的特例**：取 $\phi(s) = \mathbf e_s$（one-hot 向量，只有 $s$ 位置为 1），则 $\hat v(s, \mathbf w) = w_s$（直接索引）；$\nabla_{\mathbf w}\hat v(s,\mathbf w) = \mathbf e_s$ → 更新只动 $w_s$ → **恢复表格 TD**。

### 8.2.4 示例：特征向量比较

5×5 grid，均匀策略。目标：用 $m \ll 25$ 个参数估计 25 个状态值。

**多项式特征**（基于格子的行 $x$、列 $y$）：

| 特征 $\phi$ | 维度 $m$ | 拟合曲面 |
| --- | --- | --- |
| $[1, x, y]$ | 3 | 2D 平面 |
| $[1, x, y, x^2, y^2, xy]$ | 6 | 二次曲面 |
| 加三次项 | 10 | 三次曲面 |

**Fourier 特征**：$\phi(s) = [\cos(\pi(c_1 x + c_2 y))]_{c_1, c_2 \in \{0,\dots,q\}}$
| $q$ | 维度 $m$ |
| --- | --- |
| 1 | 4 |
| 2 | 9 |
| 3 | 16 |

**关键观察**：
- 维度越高越精确
- **但因近似能力受限，估计误差不能降到 0**——这是 FA 的代价
- 实践中往往要在**精度 vs 参数量**间取舍

### 8.2.5 理论分析（线性情况）

**确定性版**（期望形式 + 常步长）：$\mathbf w_{t+1} = \mathbf w_t + \alpha\,\mathbb E[(R + \gamma \phi(S')^T \mathbf w - \phi(S)^T \mathbf w)\phi(S)]$。

> **Lemma 8.1**：上式期望可写为
> $$\mathbb E[\cdot] = \mathbf b - A\,\mathbf w_t$$
> 其中
> $$A = \Phi^T D(I - \gamma P_\pi)\Phi,\quad \mathbf b = \Phi^T D\,\mathbf r_\pi$$

收敛点：
$$\mathbf w^* = A^{-1}\mathbf b$$

**$A$ 可逆且正定**的证明思路：
- $A = \Phi^T D \Phi - \gamma \Phi^T D P_\pi \Phi$
- $D = \text{diag}(\mathbf d_\pi)$，$\mathbf d_\pi^T P_\pi = \mathbf d_\pi^T$（平稳）
- 用 $P_\pi \mathbf 1 = \mathbf 1$ 及对角占优 → $A$ 正定

### Projected Bellman Error

**三种目标函数对照**：

| 目标 | 公式 | 备注 |
| --- | --- | --- |
| **真误差** $J_E$ | $\|\hat{\mathbf v}(\mathbf w) - \mathbf v_\pi\|_D^2$ | 最直接，但依赖未知 $\mathbf v_\pi$ |
| **Bellman 误差** $J_{BE}$ | $\|\hat{\mathbf v}(\mathbf w) - T_\pi(\hat{\mathbf v}(\mathbf w))\|_D^2$ | 可能无法降到 0（$\hat{\mathbf v}$ 受限） |
| **投影 Bellman 误差** $J_{PBE}$ | $\|\hat{\mathbf v}(\mathbf w) - M T_\pi(\hat{\mathbf v}(\mathbf w))\|_D^2$ | **TD-Linear 实际最小化的就是它** |

其中
- $T_\pi(\mathbf x) = \mathbf r_\pi + \gamma P_\pi \mathbf x$ —— Bellman 算子
- $M = \Phi(\Phi^T D \Phi)^{-1}\Phi^T D$ —— 把任意向量**投影到 $\Phi$ 张成的子空间**（按 $D$-加权范数）

**几何直观**：
- 真值 $\mathbf v_\pi$ 在 $\mathbb R^n$ 中
- 我们能表示的所有 $\hat v$ 构成子空间 $\{\Phi \mathbf w : \mathbf w \in \mathbb R^m\}$
- TD-Linear 不能让 $\hat v = \mathbf v_\pi$（一般不在子空间）；但它**找到 $T_\pi(\hat v)$ 在子空间的投影**——一种"最不抖"的不动点

**误差界**：
$$\|\Phi \mathbf w^* - \mathbf v_\pi\|_D \le \frac{1}{1-\gamma} \min_{\mathbf w} \|\hat{\mathbf v}(\mathbf w) - \mathbf v_\pi\|_D$$

界比较松（尤其 $\gamma \to 1$ 时分母变小，界变大），主要理论意义。

### Least-Squares TD (LSTD)

直接用样本均值估计 $A, \mathbf b$：
$$\hat A_t = \sum_{k=0}^{t-1}\phi(s_k)(\phi(s_k) - \gamma\phi(s_{k+1}))^T$$
$$\hat{\mathbf b}_t = \sum_{k=0}^{t-1} r_{k+1}\phi(s_k)$$
$$\mathbf w_t = \hat A_t^{-1}\hat{\mathbf b}_t$$

**优点**：样本效率更高、收敛更快（一步到位）。
**缺点**：
- 仅估状态值（无 $\max$，难扩展到 Q-learning）
- 仅适用线性 FA
- 需 $m \times m$ 矩阵逆——可用 **Sherman-Morrison 递推**以 $O(m^2)$/步维护 $\hat A^{-1}$

## 8.3 基于 FA 的动作值 TD 学习

### 8.3.1 Sarsa with FA

$$\boxed{\mathbf w_{t+1} = \mathbf w_t + \alpha_t [r_{t+1} + \gamma \hat q(s_{t+1}, a_{t+1}, \mathbf w_t) - \hat q(s_t, a_t, \mathbf w_t)]\,\nabla_{\mathbf w}\hat q(s_t, a_t, \mathbf w_t)}$$

```
Initialize: w_0, π_0 ← ε-greedy(q̂(·,·,w_0))
For each episode:
    s_0 ← initial; a_0 ← π_0(·|s_0)
    For t = 0, 1, ...:
        Observe r_{t+1}, s_{t+1}; a_{t+1} ← π_t(·|s_{t+1})
        δ_t = r_{t+1} + γ q̂(s_{t+1}, a_{t+1}, w_t) - q̂(s_t, a_t, w_t)
        w_{t+1} ← w_t + α · δ_t · ∇_w q̂(s_t, a_t, w_t)
        π_{t+1} ← ε-greedy(q̂(·,·,w_{t+1})) on s_t
        s_t ← s_{t+1}; a_t ← a_{t+1}
```

### 8.3.2 Q-Learning with FA

$$\boxed{\mathbf w_{t+1} = \mathbf w_t + \alpha_t [r_{t+1} + \gamma \max_a \hat q(s_{t+1}, a, \mathbf w_t) - \hat q(s_t, a_t, \mathbf w_t)]\,\nabla_{\mathbf w}\hat q(s_t, a_t, \mathbf w_t)}$$

> ⚠️ 本节算法虽用函数表示 $q$，但**策略 $\pi$ 仍用表格 / argmax**——所以**动作集合仍假设有限**（连续动作需 Ch 9 策略梯度）。

## 8.4 Deep Q-Learning (DQN)

最早最成功的 deep RL 算法之一（DeepMind 2013 Atari）。

### 8.4.1 目标函数

**平方 Bellman 最优误差**：
$$J(\mathbf w) = \mathbb E\Bigl[\bigl(R + \gamma \max_{a \in \mathcal A(S')} \hat q(S', a, \mathbf w) - \hat q(S, A, \mathbf w)\bigr)^2\Bigr]$$

**关键问题**：$\mathbf w$ 在 $\hat q(S, A, \mathbf w)$ **与** 目标 $\max_a \hat q(S', a, \mathbf w)$ 中**双重出现** → 求梯度时形成自循环；目标随 $\mathbf w$ 变化 → **训练不稳定**。

### 两大关键技术

#### 1. **目标网络 Target Network**
- **主网络** $\mathbf w$：每步更新
- **目标网络** $\mathbf w_T$：只用于计算 TD target $r + \gamma \max_a \hat q(s', a, \mathbf w_T)$；**每 $C$ 步同步一次** $\mathbf w_T \leftarrow \mathbf w$

效果：
- 目标在 $C$ 步内**固定**，类似监督学习的固定 label → 大大稳定训练
- 梯度计算变干净：
$$\nabla_{\mathbf w} J = -\mathbb E\bigl[(R + \gamma \max_a \hat q(S', a, \mathbf w_T) - \hat q(S, A, \mathbf w))\nabla_{\mathbf w}\hat q(S, A, \mathbf w)\bigr]$$

#### 2. **经验回放 Experience Replay**
- 把经验 $(s, a, r, s')$ 存入 **replay buffer** $\mathcal B$
- 训练时**从 $\mathcal B$ 中均匀随机抽 mini-batch**

**为什么需要？**
- 目标函数 $J$ 中 $(S, A)$ 的分布。最简单的合理假设是**均匀**。但 episode 是顺序样本——相邻样本**强相关**、不均匀。
- experience replay **打破时间相关性**，使分布接近 iid 均匀
- **副作用**：每个样本可被**多次复用**，提高**样本效率**（深度模型训练成本高，这点很重要）

### 算法 8.3：DQN (off-policy, 完整伪代码)

```
Input: replay buffer size N, mini-batch size M, target update period C,
       discount γ, learning rate α, exploration ε
Initialize: main network w (random), target network w_T ← w
            replay buffer B ← ∅

For each episode:
    s_0 ← initial state
    For t = 0, 1, ...:
        # 1. ε-greedy 行为策略采样
        with prob ε: a_t ← random
        else: a_t ← argmax_a q̂(s_t, a, w)

        # 2. 与环境交互
        Observe r_{t+1}, s_{t+1}

        # 3. 存入 replay buffer
        Store (s_t, a_t, r_{t+1}, s_{t+1}) into B

        # 4. 从 B 采 mini-batch 训练主网络
        sample {(s_i, a_i, r_i, s'_i)}_{i=1}^M from B uniformly
        For each (s, a, r, s'):
            y_i ← r + γ max_a q̂(s', a, w_T)    # 用目标网络
        L(w) ← (1/M) Σ_i (y_i - q̂(s_i, a_i, w))^2
        w ← w - α · ∇_w L                       # 梯度下降

        # 5. 每 C 步同步目标网络
        if t mod C == 0: w_T ← w

        s_t ← s_{t+1}
```

> 实践中 $\mathbf w$ 用 PyTorch / TF 自动求导更新；**不**手写 $\nabla_{\mathbf w}\hat q$。

### 8.4.2 示例
5×5 grid，目标学全局最优：
- 行为策略均匀，**1000 步 episode** → mini-batch 100 → 收敛
- 网络结构：
  - 3 输入（行/列/动作，归一化）→ 100 隐 → 1 输出
  - 或 2 输入（行/列）→ 5 输出（5 个动作的 q 值）
- **vs 表格 Q-learning**：表格需 ~100,000 步；DQN 仅 1000 步——**FA 泛化 + 经验回放复用**
- 若 episode 仅 100 步：loss 收敛到 0，但状态值误差不收敛——**样本太少**，模型只学了少数 $(s,a)$ 上的值

## 8.5 总结

| 主线 | 方法 |
| --- | --- |
| **从表格到函数** | 用 $\hat v(s, \mathbf w)$ 或 $\hat q(s,a,\mathbf w)$ 替代表 |
| **从线性到神经网络** | NN 自学非线性特征 |
| **稳定化技巧** | 目标网络、经验回放 |

**关键认识**：
- TD-Linear **不是**在最小化 $J_E$（不知道 $\mathbf v_\pi$），而是在**最小化投影 Bellman 误差 $J_{PBE}$**
- 平稳分布 $\mathbf d_\pi$ 在 FA 中扮演关键角色——加权范数；Ch 9 策略梯度仍会用到
- DQN 用 2 个核心技巧（目标网络 + 经验回放）解决稳定性问题

## 8.6 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| 表格 vs FA 关键差别？ | 更新方式；FA 省存储但有近似误差；FA 更新会泛化到邻近状态 |
| 表格是 FA 的特例吗？ | 是，$\phi(s) = \mathbf e_s$ 时 |
| 平稳分布是什么？为何重要？ | 长期访问频率；定义合理目标函数（Ch 9 仍用） |
| 平稳分布存在条件？ | Markov 链 regular（不可约 + 非周期）——$\varepsilon$-greedy 自动保证 |
| 线性 FA 优缺点？ | 理论清晰；表达受限；特征选择难；NN 更通用 |
| TD-Linear 最小化什么？ | 投影 Bellman 误差 $J_{PBE}$，不是真误差 $J_E$ |
| LSTD 优点？局限？ | 一步解、样本效率高；仅状态值、仅线性 FA |
| 为何 DQN 需要 experience replay？ | 满足 $(S,A)$ 均匀分布假设；打破时间相关；提高样本效率 |
| 表格 Q-learning 能用 replay 吗？ | 可以——它本就 off-policy |
| 为何 DQN 需要目标网络？ | 简化梯度计算；目标固定一段时间，训练稳定 |
| 目标网络同步频率 $C$ 怎么选？ | 经验调参；C 太小则目标抖动；太大则学习滞后；常 1000-10000 |
| 用 NN 时如何更新参数？ | 用神经网络训练工具链，不是手写梯度 |

## 🧠 公式速查

| 名称 | 公式 |
| --- | --- |
| 线性近似 | $\hat v(s, \mathbf w) = \phi^T(s)\mathbf w$ |
| TD with FA | $\mathbf w \leftarrow \mathbf w + \alpha\,\delta_t\,\nabla_{\mathbf w}\hat v$，$\delta_t = r + \gamma\hat v(s', \mathbf w) - \hat v(s, \mathbf w)$ |
| TD-Linear | $\mathbf w \leftarrow \mathbf w + \alpha[r + \gamma\phi^T(s')\mathbf w - \phi^T(s)\mathbf w]\,\phi(s)$ |
| 平稳分布 | $\mathbf d_\pi^T = \mathbf d_\pi^T P_\pi$ |
| TD-Linear 收敛点 | $\mathbf w^* = A^{-1}\mathbf b$，$A = \Phi^T D(I-\gamma P_\pi)\Phi$，$\mathbf b = \Phi^T D\mathbf r_\pi$ |
| 投影矩阵 | $M = \Phi(\Phi^T D\Phi)^{-1}\Phi^T D$ |
| Sarsa-FA | $\mathbf w \leftarrow \mathbf w + \alpha\,\delta_t\,\nabla_{\mathbf w}\hat q$，$\delta_t = r + \gamma\hat q(s', a', \mathbf w) - \hat q(s,a,\mathbf w)$ |
| Q-learning-FA | 同上，$\delta_t = r + \gamma\max_a \hat q(s', a, \mathbf w) - \hat q(s,a,\mathbf w)$ |
| DQN 损失 | $L = \mathbb E[(r + \gamma\max_a\hat q(s', a, \mathbf w_T) - \hat q(s,a,\mathbf w))^2]$ |

## 🔗 相关
- 上一章：[[Chapter 7 - Temporal-Difference Methods]]
- 下一章：[[Chapter 9 - Policy Gradient Methods]]
- 返回：[[Home]]
