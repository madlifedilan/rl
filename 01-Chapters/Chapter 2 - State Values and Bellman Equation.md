---
title: 第 2 章 · 状态值与贝尔曼方程 State Values & Bellman Equation
chapter: 2
tags: [chapter, bellman-equation, value-function, policy-evaluation, action-value]
---

# 第 2 章 · 状态值与贝尔曼方程

> 本章引入两个**核心概念**——状态值 (state value) 与动作值 (action value)，以及一个**重要工具**——贝尔曼方程 (Bellman equation)。求解贝尔曼方程得到状态值的过程称为 **策略评估 (policy evaluation)**。

## 2.0 在本书的位置

本章是"基础工具"主线的第一站：用 Bellman 方程把"return 的递推依赖"形式化，得到评估策略好坏的统一指标——状态值。从本章往后：
- 第 3 章基于状态值定义"最优"，得 **Bellman 最优方程**
- 第 4 章把求解算法组装成 **值迭代/策略迭代**
- 第 5–7 章逐步去掉模型依赖（model-free）

## 2.1 动机示例 1：为什么 return 很重要？

考察三个在 $s_1$ 处不同的策略（4 格世界 $s_1 \to s_2 \to s_4$ 横，$s_3$ 在 $s_1$ 下方，$s_2$ 是禁区）：

| 策略 | $s_1$ 处行为 | 轨迹（从 $s_1$）|
| --- | --- | --- |
| ① 左 | $a_3$ 向下 | $s_1 \to s_3 \to s_4 \to s_4 \cdots$ |
| ② 中 | $a_2$ 向右进入禁区 | $s_1 \to s_2 \to s_4 \to s_4 \cdots$ |
| ③ 右 | 0.5 向右 / 0.5 向下 | 两条轨迹混合 |

折扣回报（$\gamma\in(0,1)$）：
$$\text{return}_1 = 0 + \gamma\cdot 1 + \gamma^2 \cdot 1 + \cdots = \gamma(1+\gamma+\gamma^2+\cdots) = \frac{\gamma}{1-\gamma}$$
$$\text{return}_2 = -1 + \gamma\cdot 1 + \gamma^2 \cdot 1 + \cdots = -1 + \frac{\gamma}{1-\gamma}$$
$$\text{return}_3 = 0.5\!\left(-1 + \frac{\gamma}{1-\gamma}\right) + 0.5\!\cdot\!\frac{\gamma}{1-\gamma} = -0.5 + \frac{\gamma}{1-\gamma}$$

无论 $\gamma$ 取何值都有：
$$\boxed{\text{return}_1 > \text{return}_3 > \text{return}_2}$$

与"避开禁区最好、穿过禁区最差"的直觉一致。

> 📝 $\text{return}_3$ 严格说**不是 return**，而是 **return 的期望**——这正是后面要定义的 **状态值**。

## 2.2 动机示例 2：如何计算 return？

考虑一个 4 格循环：$s_1 \to s_2 \to s_3 \to s_4 \to s_1 \to \cdots$，奖励依次为 $r_1, r_2, r_3, r_4$。

### 方法 ① 按定义
$$v_1 = r_1 + \gamma r_2 + \gamma^2 r_3 + \gamma^3 r_4 + \gamma^4 r_1 + \cdots$$
$$v_2 = r_2 + \gamma r_3 + \gamma^2 r_4 + \gamma^3 r_1 + \cdots$$
$$\vdots$$

### 方法 ② Bootstrapping（更重要）
观察并改写：
$$v_1 = r_1 + \gamma(r_2 + \gamma r_3 + \cdots) = r_1 + \gamma v_2$$
$$v_2 = r_2 + \gamma v_3,\quad v_3 = r_3 + \gamma v_4,\quad v_4 = r_4 + \gamma v_1$$

各状态的回报**互相依赖**——从自身的"未来"导出自身的值，这就是 **bootstrapping** 思想。乍看像"无穷递归"——靠未知去算未知。但写成矩阵就清晰了：

$$\begin{pmatrix}v_1\\v_2\\v_3\\v_4\end{pmatrix} = \begin{pmatrix}r_1\\r_2\\r_3\\r_4\end{pmatrix} + \gamma\underbrace{\begin{pmatrix}0&1&0&0\\0&0&1&0\\0&0&0&1\\1&0&0&0\end{pmatrix}}_{P} \begin{pmatrix}v_1\\v_2\\v_3\\v_4\end{pmatrix}$$

简记为 $\mathbf v = \mathbf r + \gamma P \mathbf v$，解得 $\mathbf v = (I - \gamma P)^{-1} \mathbf r$。这就是贝尔曼方程的雏形——核心思想：**某状态的 return 依赖于其他状态的 return**。

## 2.3 状态值 (State Value)

### 记号
时间步 $t$，过程：$S_t \xrightarrow{A_t} S_{t+1}, R_{t+1}$，其中 $S_t, S_{t+1} \in \mathcal S$，$A_t \in \mathcal A(S_t)$，$R_{t+1}\in\mathcal R(S_t, A_t)$，**均为随机变量**。

完整轨迹：
$$S_t \xrightarrow{A_t} S_{t+1}, R_{t+1} \xrightarrow{A_{t+1}} S_{t+2}, R_{t+2} \xrightarrow{A_{t+2}} \cdots$$

折扣回报：
$$G_t \triangleq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots$$

$G_t$ 是随机变量（因为 $R_{t+1}, R_{t+2}, \ldots$ 全是随机变量）。

### 定义

**状态值** (state-value function)：
$$\boxed{v_\pi(s) \triangleq \mathbb E[G_t \mid S_t = s]}$$

### 关键性质
- 依赖于 $s$ 起点（这是条件期望的条件）
- 依赖于 $\pi$（不同策略生成不同轨迹）
- **不依赖** $t$（一旦 $\pi$ 给定即确定，与具体时刻无关）

### 状态值 vs return
- 若策略和模型**都确定**：起点固定 → 轨迹固定 → return 唯一 → **状态值 = return**
- 若任一为随机：起点固定 → 多条不同轨迹 → return 是随机变量 → **状态值 = 所有 return 的均值**

> 💡 用状态值评估策略比直接用 return 更**正式**——更大的状态值意味着更好的策略。后续最优策略的定义就是基于状态值。

## 2.4 贝尔曼方程

### 推导起点
利用 $G_t = R_{t+1} + \gamma G_{t+1}$：
$$v_\pi(s) = \mathbb E[G_t \mid S_t = s] = \mathbb E[R_{t+1} \mid S_t = s] + \gamma\, \mathbb E[G_{t+1} \mid S_t = s]$$

### Step 1: 立即奖励的均值
用**全期望公式 (law of total expectation)**：
$$\mathbb E[R_{t+1} \mid S_t = s] = \sum_a \pi(a|s)\, \mathbb E[R_{t+1} \mid S_t = s, A_t = a] = \sum_a \pi(a|s) \sum_r p(r|s,a)\, r$$

### Step 2: 未来奖励的均值
同样先按 $s'$ 条件分解，再用 **Markov 性** $\mathbb E[G_{t+1}\mid S_t, S_{t+1}] = \mathbb E[G_{t+1}\mid S_{t+1}]$：
$$\begin{aligned}
\mathbb E[G_{t+1}\mid S_t=s] &= \sum_{s'} \mathbb E[G_{t+1}\mid S_t=s, S_{t+1}=s']\, p(s'|s)\\
&\overset{\text{Markov}}{=} \sum_{s'} \mathbb E[G_{t+1}\mid S_{t+1}=s']\, p(s'|s)\\
&= \sum_{s'} v_\pi(s')\, p(s'|s)\\
&= \sum_{s'} v_\pi(s') \sum_a p(s'|s,a)\pi(a|s)
\end{aligned}$$

### 合并 → 贝尔曼方程
$$\boxed{ v_\pi(s) = \sum_a \pi(a|s) \Bigl[ \underbrace{\sum_r p(r|s,a)\, r}_{\text{立即奖励均值}} + \gamma \underbrace{\sum_{s'} p(s'|s,a)\, v_\pi(s')}_{\text{未来奖励均值}} \Bigr], \quad \forall s \in \mathcal S }$$

要点：
- 这是 **一组线性方程**（对每个 $s\in\mathcal S$ 各一个），**不是单个方程**——所以 $v_\pi(s)$ 依赖 $v_\pi(s')$ 不矛盾
- $\pi(a|s)$ 给定 → 求解 $v_\pi$ 即 **策略评估 (policy evaluation)**
- $p(r|s,a), p(s'|s,a)$ 是 **模型 (model/dynamics)**；本章假设已知；第 5+ 章去掉这一假设

### 三种等价写法

**写法 1（标准）**：上面的方框公式。

**写法 2（联合 $p(s',r|s,a)$）**：用 $p(r|s,a)=\sum_{s'}p(s',r|s,a)$ 和 $p(s'|s,a)=\sum_r p(s',r|s,a)$ 合并：
$$v_\pi(s) = \sum_a \pi(a|s) \sum_{s',\,r} p(s', r|s,a)\,[r + \gamma v_\pi(s')]$$
（Sutton & Barto 第 3 章常用的形式）

**写法 3（奖励只依赖 $s'$）**：若 $r = r(s')$，则 $p(r(s')|s,a) = p(s'|s,a)$：
$$v_\pi(s) = \sum_a \pi(a|s) \sum_{s'} p(s'|s,a)\,[r(s') + \gamma v_\pi(s')]$$

## 2.5 计算示例

### 例 1（确定策略，Figure 2.4）

策略：$\pi(a_3|s_1)=1, \pi(a_2|s_2)=1, \pi(a_2|s_3)=1, \pi(a_5|s_4)=1$（4 格世界，$s_4$ 为目标）。
转移：$p(s_3|s_1,a_3)=1, p(s_4|s_2,a_2)=1, p(s_4|s_3,a_2)=1, p(s_4|s_4,a_5)=1$。
奖励：$p(0|s_1,a_3)=1, p(1|s_2,a_2)=p(1|s_3,a_2)=p(1|s_4,a_5)=1$。

代入贝尔曼方程：
$$v_\pi(s_1) = 0 + \gamma v_\pi(s_3)$$
$$v_\pi(s_2) = 1 + \gamma v_\pi(s_4)$$
$$v_\pi(s_3) = 1 + \gamma v_\pi(s_4)$$
$$v_\pi(s_4) = 1 + \gamma v_\pi(s_4)$$

逐步求解（**从末端往回**）：
$$v_\pi(s_4) = \frac{1}{1-\gamma},\ v_\pi(s_3)=v_\pi(s_2)=\frac{1}{1-\gamma},\ v_\pi(s_1) = \frac{\gamma}{1-\gamma}$$

$\gamma = 0.9$：$v(s_4)=v(s_3)=v(s_2)=10,\ v(s_1)=9$。

### 例 2（随机策略，Figure 2.5）

策略：$\pi(a_2|s_1)=\pi(a_3|s_1)=0.5$，其它同例 1。
奖励：在 $s_1$ 选 $a_2$（撞禁区）得 $r=-1$；选 $a_3$ 得 $r=0$。

代入：
$$v_\pi(s_1) = 0.5[0 + \gamma v_\pi(s_3)] + 0.5[-1 + \gamma v_\pi(s_2)] = -0.5 + \frac{\gamma}{1-\gamma}$$

$\gamma = 0.9$：$v_\pi(s_1) = -0.5 + 9 = 8.5$，其余仍为 $10$。

**对比**：$v_{\pi_1}(s_i) \ge v_{\pi_2}(s_i)$ 对所有 $i$ 成立 → **策略 1 更好**，与"避开禁区"直觉一致。

## 2.6 矩阵-向量形式

### 整合到向量
定义两个由策略**卷掉动作维度**得到的量：
$$r_\pi(s) \triangleq \sum_a \pi(a|s) \sum_r p(r|s,a) r$$
$$p_\pi(s'|s) \triangleq \sum_a \pi(a|s)\, p(s'|s,a)$$

则贝尔曼方程化为：
$$v_\pi(s) = r_\pi(s) + \gamma \sum_{s'} p_\pi(s'|s) v_\pi(s')$$

设 $n = |\mathcal S|$，把 $v_\pi, r_\pi \in \mathbb R^n$ 列向量，$P_\pi \in \mathbb R^{n\times n}$ 取 $[P_\pi]_{ij} = p_\pi(s_j|s_i)$：
$$\boxed{\mathbf v_\pi = \mathbf r_\pi + \gamma P_\pi \mathbf v_\pi}$$

### 4 格示例展开（书 Figure 2.6）
$$\begin{pmatrix} v_\pi(s_1)\\v_\pi(s_2)\\v_\pi(s_3)\\v_\pi(s_4)\end{pmatrix} = \begin{pmatrix} 0.5(0)+0.5(-1)\\ 1\\ 1\\ 1 \end{pmatrix} + \gamma \underbrace{\begin{pmatrix} 0&0.5&0.5&0 \\ 0&0&0&1\\ 0&0&0&1\\ 0&0&0&1\end{pmatrix}}_{P_\pi}\begin{pmatrix} v_\pi(s_1)\\v_\pi(s_2)\\v_\pi(s_3)\\v_\pi(s_4)\end{pmatrix}$$

可验证 $P_\pi \mathbf 1 = \mathbf 1$。

### $P_\pi$ 的两个关键性质
1. **非负**：$P_\pi \ge 0$（元素级）
2. **随机矩阵 (stochastic)**：行和为 1，即 $P_\pi \mathbf 1 = \mathbf 1$

这两条是后续证明 $(I-\gamma P_\pi)$ 可逆、迭代收敛的基础。

## 2.7 求解贝尔曼方程

### 2.7.1 闭式解
$$\mathbf v_\pi = (I - \gamma P_\pi)^{-1} \mathbf r_\pi$$

**$(I-\gamma P_\pi)$ 可逆的证明（Gershgorin 圆盘定理）**：
- 第 $i$ 个圆盘：圆心 $1-\gamma p_\pi(s_i|s_i)$，半径 $\sum_{j\ne i}\gamma p_\pi(s_j|s_i)$
- 由 $\gamma<1$ 且行和为 1：半径 $= \gamma(1 - p_\pi(s_i|s_i)) < 1-\gamma p_\pi(s_i|s_i)$
- 所有圆盘**不包含原点** → $(I-\gamma P_\pi)$ 无零特征值 → 可逆

**Neumann 级数展开**：
$$(I - \gamma P_\pi)^{-1} = I + \gamma P_\pi + \gamma^2 P_\pi^2 + \gamma^3 P_\pi^3 + \cdots$$
直观：从 $s$ 出发经 $k$ 步到 $s'$ 的概率乘 $\gamma^k$ 全部累加，正好是状态值的级数定义。

由此可得三个**保序性 / 单调性**：
- $(I-\gamma P_\pi)^{-1} \ge I \ge 0$
- 对任意 $\mathbf r \ge 0$：$(I-\gamma P_\pi)^{-1}\mathbf r \ge \mathbf r \ge 0$
- $\mathbf r_1 \ge \mathbf r_2 \Rightarrow (I-\gamma P_\pi)^{-1}\mathbf r_1 \ge (I-\gamma P_\pi)^{-1}\mathbf r_2$

### 2.7.2 迭代解（实用）

闭式解涉及矩阵求逆，规模大时不实用。改用迭代：
$$\mathbf v_{k+1} = \mathbf r_\pi + \gamma P_\pi \mathbf v_k,\quad k=0,1,2,\ldots$$

任意初值 $\mathbf v_0$ 出发，$\mathbf v_k \to \mathbf v_\pi$。

**收敛性证明（完整版）**：
令 $\delta_k = \mathbf v_k - \mathbf v_\pi$。代入 $\mathbf v_{k+1}, \mathbf v_k$ 关系：
$$\delta_{k+1} + \mathbf v_\pi = \mathbf r_\pi + \gamma P_\pi(\delta_k + \mathbf v_\pi)$$
$$\Rightarrow \delta_{k+1} = \gamma P_\pi \delta_k - \mathbf v_\pi + (\mathbf r_\pi + \gamma P_\pi \mathbf v_\pi) = \gamma P_\pi \delta_k$$
（第二项为零因为 $\mathbf v_\pi$ 满足贝尔曼方程）
$$\Rightarrow \delta_{k+1} = \gamma^{k+1} P_\pi^{k+1} \delta_0$$
由 $P_\pi$ 元素 $\in [0,1]$，$P_\pi^k$ 元素仍有界；$\gamma^k \to 0$，故 $\delta_k \to 0$。$\square$

**迭代策略评估伪代码**：
```
Input: policy π, MDP (S, A, p(s'|s,a), p(r|s,a)), γ ∈ (0,1)
       tolerance ε > 0

Initialize: v_0(s) ← 0  for all s ∈ S  (or any guess)

For k = 0, 1, 2, ... until ||v_{k+1} - v_k||_∞ < ε:
    For each s ∈ S:
        v_{k+1}(s) ← Σ_a π(a|s) [ Σ_r p(r|s,a) r
                                 + γ Σ_{s'} p(s'|s,a) v_k(s') ]

Return: v_π ≈ v_{k+1}
```

> **实现细节**：可以"同步更新"（先算全部 $v_{k+1}$ 再覆盖）或"异步更新"（in-place，立即用新值）。异步通常更快且仍收敛——这是第 4 章值迭代的 Gauss-Seidel 风格。

### 2.7.3 数值示例（5×5 grid，Figure 2.7）
$r_{\text{boundary}} = r_{\text{forbidden}} = -1,\ r_{\text{target}} = 1,\ \gamma = 0.9$。
- **"好"策略**：状态值多为正，最高 10.0 出现在目标附近
- **"坏"策略**：状态值多为负（穿越禁区）
- 关键现象：**两个不同策略可有完全相同的状态值** → 状态值不是策略的唯一指纹（只是评估指标）

## 2.8 从状态值到动作值 (Action Value)

### 定义
$$\boxed{q_\pi(s,a) \triangleq \mathbb E[G_t \mid S_t = s, A_t = a]}$$

注意：动作值依赖于**状态-动作对** $(s,a)$，**不是**单个 $a$。更严谨地叫 **state-action value**，但习惯简称 action value。

### 状态值 ↔ 动作值 的两个关系

**关系 ①（由 $q$ 得 $v$）**：条件期望的链式法则
$$\underbrace{\mathbb E[G_t|S_t=s]}_{v_\pi(s)} = \sum_a \underbrace{\mathbb E[G_t|S_t=s, A_t=a]}_{q_\pi(s,a)}\,\pi(a|s)$$
$$\boxed{v_\pi(s) = \sum_a \pi(a|s)\, q_\pi(s,a)}$$
→ 状态值是该状态下动作值的**加权平均**（权重是 $\pi$）。

**关系 ②（由 $v$ 得 $q$）**：对比贝尔曼方程
$$\boxed{q_\pi(s,a) = \sum_r p(r|s,a) r + \gamma \sum_{s'} p(s'|s,a) v_\pi(s')}$$

两式互为表里——一个硬币的两面。

### 计算示例 + 初学者常见错误

针对 Figure 2.8 的随机策略（$s_1$ 处 $\pi(a_2|s_1)=\pi(a_3|s_1)=0.5$）：

策略**选**的动作 $q_\pi$（直接套②）：
$$q_\pi(s_1, a_2) = -1 + \gamma v_\pi(s_2),\quad q_\pi(s_1, a_3) = 0 + \gamma v_\pi(s_3)$$

> 🚨 **常见错误**：对策略**不会选**的动作（$a_1, a_4, a_5$），把 $q_\pi$ 直接设 0 或忽略。**这是错的！**

正确做法：仍然按②算——想象"如果**这次**就选这个动作，下一步又回到 $\pi$ 走"：
$$q_\pi(s_1, a_1) = -1 + \gamma v_\pi(s_1)\quad (\text{撞墙反弹回 }s_1)$$
$$q_\pi(s_1, a_4) = -1 + \gamma v_\pi(s_1)$$
$$q_\pi(s_1, a_5) = 0 + \gamma v_\pi(s_1)$$

**为什么这样做？**
1. **数学上**：动作值是对每个 $(s,a)$ 都有定义的量，不依赖策略是否会选
2. **算法上**：要**找到更好的策略**，必须知道每个动作的真实价值——当前策略未必最优；不算"没选的动作"等于放弃探索

验证关系 ①：
$$v_\pi(s_1) = 0.5\,q_\pi(s_1,a_2) + 0.5\,q_\pi(s_1,a_3) = 0.5[\gamma v_\pi(s_3)] + 0.5[-1+\gamma v_\pi(s_2)]$$
与之前直接用贝尔曼方程算的一致。

### 基于动作值的贝尔曼方程

把 ① 代入 ②：
$$q_\pi(s,a) = \sum_r p(r|s,a) r + \gamma \sum_{s'} p(s'|s,a) \sum_{a'} \pi(a'|s') q_\pi(s', a')$$

**矩阵形式**：
$$\mathbf q_\pi = \tilde{\mathbf r} + \gamma P\, \Pi\, \mathbf q_\pi$$
其中：
- $\mathbf q_\pi$ 由 $(s,a)$ 对索引，$[\mathbf q_\pi]_{(s,a)} = q_\pi(s,a)$
- $\tilde{\mathbf r}$ 也由 $(s,a)$ 索引，$[\tilde{\mathbf r}]_{(s,a)} = \sum_r p(r|s,a) r$
- $P$ 行索引为 $(s,a)$、列索引为 $s'$，$[P]_{(s,a),s'} = p(s'|s,a)$
- $\Pi$ 为**块对角矩阵**：行索引 $s'$、列索引 $(s',a')$，$[\Pi]_{s',(s',a')} = \pi(a'|s')$，其它为 0

**关键观察**：
- $\tilde{\mathbf r}, P$ **与策略无关**，只由模型决定
- 策略全部嵌入 $\Pi$ 中

这种"模型与策略解耦"的形式对推导 off-policy 算法（第 7 章）很有用。同样是压缩映射、有唯一解、可迭代求解。

## 2.9 Q&A 精要

| 问题 | 回答精要 |
| --- | --- |
| 状态值与 return 关系？ | 状态值 = returns 的均值（随机情形）；确定情形下两者相等 |
| 为什么关心状态值？ | 用于评估策略；**最优策略是基于状态值定义的**（第 3 章） |
| 为什么关心贝尔曼方程？ | 它是分析/计算状态值的**工具** |
| 为什么矩阵-向量形式重要？ | 多状态线性方程必须联立；矩阵形式给闭式解与迭代解 |
| 为什么"策略评估"叫这个名字？ | 求解 Bellman 方程 = 得 $v_\pi$ = 评估 $\pi$ |
| 状态值与动作值关系？ | $v_\pi = \sum_a \pi(a\|s) q_\pi$；$q_\pi$ 依赖下一状态的 $v_\pi$ |
| 为什么关心策略不选的动作？ | 探索更好的动作；当前策略未必最优 |

## 🧠 公式速查

| 名称 | 公式 |
| --- | --- |
| 状态值定义 | $v_\pi(s) = \mathbb E[G_t \mid S_t = s]$ |
| 动作值定义 | $q_\pi(s,a) = \mathbb E[G_t \mid S_t = s, A_t = a]$ |
| 贝尔曼方程（标量） | $v_\pi(s) = \sum_a \pi(a\|s)[\sum_r p(r\|s,a) r + \gamma \sum_{s'} p(s'\|s,a) v_\pi(s')]$ |
| 贝尔曼方程（联合 $p(s',r\|s,a)$） | $v_\pi(s) = \sum_a \pi(a\|s) \sum_{s',r} p(s',r\|s,a)[r+\gamma v_\pi(s')]$ |
| 贝尔曼方程（矩阵） | $\mathbf v_\pi = \mathbf r_\pi + \gamma P_\pi \mathbf v_\pi$ |
| 闭式解 | $\mathbf v_\pi = (I - \gamma P_\pi)^{-1} \mathbf r_\pi$ |
| Neumann 展开 | $(I - \gamma P_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k P_\pi^k$ |
| 迭代解 | $\mathbf v_{k+1} = \mathbf r_\pi + \gamma P_\pi \mathbf v_k$ |
| $v$↔$q$ ① | $v_\pi(s)=\sum_a \pi(a\|s) q_\pi(s,a)$ |
| $v$↔$q$ ② | $q_\pi(s,a)=\sum_r p(r\|s,a)r + \gamma \sum_{s'} p(s'\|s,a) v_\pi(s')$ |
| 动作值 Bellman | $\mathbf q_\pi = \tilde{\mathbf r} + \gamma P \Pi\, \mathbf q_\pi$ |

## 🔗 相关
- 上一章：[[Chapter 1 - Basic Concepts]]
- 下一章：[[Chapter 3 - Optimal State Values and Bellman Optimality Equation]]
- 返回：[[Home]]
