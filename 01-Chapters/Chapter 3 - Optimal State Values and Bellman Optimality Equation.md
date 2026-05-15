---
title: 第 3 章 · 最优状态值与贝尔曼最优方程 BOE
chapter: 3
tags: [chapter, bellman-optimality, optimal-policy, contraction-mapping, fixed-point]
---

# 第 3 章 · 最优状态值与贝尔曼最优方程 (BOE)

> **核心概念**：最优状态值 (optimal state value)  →  最优策略的定义。
> **核心工具**：贝尔曼最优方程 (Bellman Optimality Equation, BOE)。
> 整个 RL 学科的终极目标就是寻找最优策略——本章给出其严格定义、存在性、唯一性与求解原理。本章数学密度较高，但回报巨大：很多"为什么这样"在这里得到回答。

## 3.0 在本书的位置

- 第 2 章：给定 $\pi$ 的 Bellman 方程 → $v_\pi$
- 第 3 章（本章）：BOE 同时刻画 $v^*$ 与 $\pi^*$
- 第 4 章：把 BOE 的迭代算法实现为 **Value Iteration / Policy Iteration**

## 3.1 动机示例：如何改进策略？

考察一个**坏策略**：在 $s_1$ 处选 $a_2$（$r=-1$，进禁区 $s_2$）。其余状态在 $s_2/s_3/s_4$ 都选合理动作。$\gamma = 0.9$。

### Step 1：解策略的 Bellman 方程
$$v_\pi(s_1) = -1 + \gamma v_\pi(s_2)$$
$$v_\pi(s_2) = 1 + \gamma v_\pi(s_4)$$
$$v_\pi(s_3) = 1 + \gamma v_\pi(s_4)$$
$$v_\pi(s_4) = 1 + \gamma v_\pi(s_4)$$

解得：$v_\pi(s_4) = v_\pi(s_3) = v_\pi(s_2) = 10,\quad v_\pi(s_1) = -1 + 0.9 \cdot 10 = 8$。

### Step 2：计算 $s_1$ 处所有动作值
$$q_\pi(s_1,a_1) = -1 + \gamma v_\pi(s_1) = -1 + 0.9 \cdot 8 = 6.2$$
$$q_\pi(s_1,a_2) = -1 + \gamma v_\pi(s_2) = -1 + 9 = 8$$
$$q_\pi(s_1,a_3) = 0 + \gamma v_\pi(s_3) = 0 + 9 = 9 \leftarrow \text{最大}$$
$$q_\pi(s_1,a_4) = -1 + \gamma v_\pi(s_1) = 6.2$$
$$q_\pi(s_1,a_5) = 0 + \gamma v_\pi(s_1) = 7.2$$

### Step 3：贪心更新
$a_3$ 的动作值最大 → 把策略在 $s_1$ 处更新为 $\pi(a_3|s_1)=1$。新策略**严格更好**。

> 💡 **核心思想**：把策略更新为选取最大动作值 $q_\pi(s,a)$ 的动作。这是众多 RL 算法（值迭代、策略迭代、Q-learning…）的共同基础。
> 后续问题：① 如果**所有**状态都坏，这种贪心还能收敛吗？② 最优策略是否一定存在？③ 唯一吗？

## 3.2 最优状态值与最优策略

**比较关系**：$\pi_1 \ge \pi_2 \iff v_{\pi_1}(s) \ge v_{\pi_2}(s),\ \forall s \in \mathcal S$（**逐状态比较**）。

> **Definition 3.1（最优策略与最优状态值）**：策略 $\pi^*$ 是 **最优** 的，如果对所有 $s$ 和任何其他策略 $\pi$，都有 $v_{\pi^*}(s) \ge v_\pi(s)$。其状态值 $v^* = v_{\pi^*}$ 称为 **最优状态值**。

四个根本问题（本章逐一回答）：
1. **存在性 (Existence)**：最优策略存在吗？
2. **唯一性 (Uniqueness)**：唯一吗？
3. **随机性 (Stochasticity)**：随机还是确定性？
4. **算法 (Algorithm)**：如何求？

## 3.3 贝尔曼最优方程 (BOE)

### 标量形式
对每个 $s$，
$$\boxed{ v(s) = \max_{\pi(s) \in \Pi(s)} \sum_a \pi(a|s) \Bigl[ \sum_r p(r|s,a) r + \gamma \sum_{s'} p(s'|s,a) v(s') \Bigr] = \max_{\pi(s)} \sum_a \pi(a|s)\, q(s,a) }$$

其中 $q(s,a) \triangleq \sum_r p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a) v(s')$。

**注意**：未知量是 $v$ 与 $\pi$。看似一个方程解两个未知——下面解释如何处理。

### 3.3.1 BOE 右侧的最大化：先 $\pi$ 后 $v$

**先验示例（解耦未知量的标准技巧）**：
$$x = \max_{y \in \mathbb R}(2x - 1 - y^2)$$
两步：① 内部 $\max_y (2x-1-y^2) = 2x-1$，达到当 $y=0$；② $x = 2x-1 \Rightarrow x=1$。

**辅助引理（"全选最大"型）**：给定 $q_1,q_2,q_3 \in \mathbb R$ 与约束 $c_i \ge 0, \sum c_i = 1$，最大化 $\sum_i c_i q_i$。
不失一般性设 $q_3 \ge q_1, q_2$。则
$$q_3 = (c_1+c_2+c_3)q_3 = \sum_i c_i q_3 \ge \sum_i c_i q_i$$
等号当且仅当 $c_3^*=1, c_1^*=c_2^*=0$。
**意义**：在概率单纯形上对线性目标，最优解是把全部概率放在最大坐标上。

**应用到 BOE**：因为 $\sum_a \pi(a|s) = 1$，
$$\sum_a \pi(a|s) q(s,a) \le \max_a q(s,a)$$
等号当且仅当 $\pi$ 把全部概率给 $a^* = \arg\max_a q(s,a)$ —— **贪心策略**。

代回 BOE 得：
$$v(s) = \max_a q(s,a)$$

### 3.3.2 矩阵-向量形式
$$\mathbf v = \max_{\pi \in \Pi}(\mathbf r_\pi + \gamma P_\pi \mathbf v) \triangleq f(\mathbf v)$$

把 $\pi$ 视作 $\mathbf v$ 的函数后，右侧是 $\mathbf v$ 的函数 $f$，BOE 写为：
$$\mathbf v = f(\mathbf v)$$
——一个**非线性不动点方程**。

### 3.3.3 压缩映射定理 (Contraction Mapping Theorem)

#### 不动点与压缩
- **不动点**：$f(x^*) = x^*$（自映射）
- **压缩映射**：$\exists \gamma \in (0,1)$ 使 $\|f(x_1) - f(x_2)\| \le \gamma \|x_1 - x_2\|$ 对所有 $x_1, x_2$ 成立

#### 三个示例（建立直觉）
1. $f(x) = 0.5 x,\ x\in\mathbb R$。不动点 $x^*=0$；$|0.5x_1 - 0.5x_2| = 0.5|x_1-x_2|$ → 0.5-压缩
2. $f(x) = Ax,\ x\in\mathbb R^n,\ \|A\|<1$。不动点 $x^*=0$；$\|Ax_1-Ax_2\| \le \|A\|\,\|x_1-x_2\|$
3. $f(x) = 0.5\sin x$。不动点 $x^*=0$；由中值定理 $|0.5\sin x_1 - 0.5\sin x_2| = |0.5\cos x_3|\,|x_1-x_2|\le 0.5|x_1-x_2|$

> **Theorem 3.1 (Banach 不动点定理)**：若 $f$ 是压缩映射，则
> - **存在**：必有不动点 $x^*$
> - **唯一**：$x^*$ 唯一
> - **算法**：迭代 $x_{k+1} = f(x_k)$ **指数级**收敛到 $x^*$，且 $\|x^* - x_n\| \le \frac{\gamma^n}{1-\gamma}\|x_1 - x_0\|$

#### 证明（4 步）

**Part 1：$\{x_k\}$ 是 Cauchy 序列**

由压缩性：
$$\|x_{k+1} - x_k\| = \|f(x_k) - f(x_{k-1})\| \le \gamma \|x_k - x_{k-1}\| \le \cdots \le \gamma^k \|x_1 - x_0\|$$

对任意 $m > n$：
$$\|x_m - x_n\| \le \sum_{i=n}^{m-1} \|x_{i+1} - x_i\| \le \sum_{i=n}^{m-1} \gamma^i \|x_1-x_0\| \le \frac{\gamma^n}{1-\gamma}\|x_1 - x_0\|$$

→ Cauchy 序列必收敛，记 $x^* = \lim_{k\to\infty} x_k$。

**Part 2：$x^*$ 是不动点**
$\|f(x_k) - x_k\| = \|x_{k+1} - x_k\| \le \gamma^k\|x_1-x_0\| \to 0$，所以 $f(x^*) = x^*$。

**Part 3：唯一性**
若 $f(x') = x'$，则 $\|x' - x^*\| = \|f(x')-f(x^*)\| \le \gamma\|x'-x^*\|$，$\gamma<1$ 强迫 $\|x'-x^*\|=0$。

**Part 4：指数收敛**
$\|x^* - x_n\| = \lim_{m\to\infty}\|x_m - x_n\| \le \frac{\gamma^n}{1-\gamma}\|x_1-x_0\|$。$\square$

> ⚠️ Note：$\|x_{n+1}-x_n\|\to 0$ **不**足以保证收敛——反例 $x_n = \sqrt n$ 满足 $\sqrt{n+1}-\sqrt n \to 0$ 但发散。必须验证 Cauchy 性。

### 3.3.4 BOE 的压缩性

> **Theorem 3.2**：BOE 的 $f(\mathbf v) = \max_\pi (\mathbf r_\pi + \gamma P_\pi \mathbf v)$ 在 **maximum norm** $\|\cdot\|_\infty$ 下是 $\gamma$-压缩映射：
> $$\|f(\mathbf v_1) - f(\mathbf v_2)\|_\infty \le \gamma \|\mathbf v_1 - \mathbf v_2\|_\infty$$

#### 证明（夹逼 + 行随机性）

设 $\pi_1^* = \arg\max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v_1)$，$\pi_2^* = \arg\max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v_2)$。
由 max 的定义：
$$f(\mathbf v_1) = \mathbf r_{\pi_1^*} + \gamma P_{\pi_1^*} \mathbf v_1 \ge \mathbf r_{\pi_2^*} + \gamma P_{\pi_2^*} \mathbf v_1$$
$$f(\mathbf v_2) = \mathbf r_{\pi_2^*} + \gamma P_{\pi_2^*} \mathbf v_2 \ge \mathbf r_{\pi_1^*} + \gamma P_{\pi_1^*} \mathbf v_2$$

因此：
$$f(\mathbf v_1) - f(\mathbf v_2) \le \mathbf r_{\pi_1^*} + \gamma P_{\pi_1^*}\mathbf v_1 - (\mathbf r_{\pi_1^*} + \gamma P_{\pi_1^*}\mathbf v_2) = \gamma P_{\pi_1^*}(\mathbf v_1 - \mathbf v_2)$$

类似得到 $f(\mathbf v_2) - f(\mathbf v_1) \le \gamma P_{\pi_2^*}(\mathbf v_2 - \mathbf v_1)$。两边夹逼：
$$\gamma P_{\pi_2^*}(\mathbf v_1 - \mathbf v_2) \le f(\mathbf v_1) - f(\mathbf v_2) \le \gamma P_{\pi_1^*}(\mathbf v_1 - \mathbf v_2)$$

对每个分量取绝对值；利用 $P_\pi$ 行随机性 $\mathbf p_i^T \mathbf x \le \|\mathbf x\|_\infty$（行非负、行和为 1，是凸组合）：
$$|[f(\mathbf v_1) - f(\mathbf v_2)]_i| \le \gamma \|\mathbf v_1 - \mathbf v_2\|_\infty$$

取最大分量得 $\|f(\mathbf v_1)-f(\mathbf v_2)\|_\infty \le \gamma\|\mathbf v_1-\mathbf v_2\|_\infty$。$\square$

## 3.4 从 BOE 求解最优策略

### 求 $\mathbf v^*$

> **Theorem 3.3 (Existence, Uniqueness, Algorithm)**：BOE 总有**唯一**解 $\mathbf v^*$，由迭代
> $$\mathbf v_{k+1} = f(\mathbf v_k) = \max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v_k)$$
> 从**任意**初值 $\mathbf v_0$ 出发指数级收敛到 $\mathbf v^*$。

这就是 **Value Iteration**（第 4 章详细实现）。

**伪代码（Value Iteration 雏形）**：
```
Input: MDP model p(s'|s,a), p(r|s,a), γ ∈ (0,1), tol ε

Initialize: v_0(s) ← arbitrary  for all s ∈ S

Repeat for k = 0, 1, 2, ...:
    For each s ∈ S:
        For each a ∈ A(s):
            q_k(s,a) ← Σ_r p(r|s,a) r + γ Σ_{s'} p(s'|s,a) v_k(s')
        v_{k+1}(s) ← max_a q_k(s,a)
        π_{k+1}(a|s) ← 1[a = argmax_a q_k(s,a)]    (greedy policy)
    Until ||v_{k+1} - v_k||_∞ < ε

Return: v^* ≈ v_{k+1},  π^*
```

### 求 $\pi^*$
$$\pi^* = \arg\max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v^*)$$
代回 BOE 得 $\mathbf v^* = \mathbf r_{\pi^*} + \gamma P_{\pi^*} \mathbf v^*$ ——所以 **BOE 是策略 $\pi^*$ 的贝尔曼方程**。

### 最优性证明

> **Theorem 3.4 (Optimality)**：BOE 的解 $\mathbf v^* = \mathbf v_{\pi^*}$ 满足 $\mathbf v^* \ge \mathbf v_\pi$ 对任意策略 $\pi$（**逐元素**）。

**证明**：对任意 $\pi$，$\mathbf v_\pi = \mathbf r_\pi + \gamma P_\pi \mathbf v_\pi$，又
$$\mathbf v^* = \max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v^*) \ge \mathbf r_\pi + \gamma P_\pi \mathbf v^*$$
两式相减：
$$\mathbf v^* - \mathbf v_\pi \ge \gamma P_\pi(\mathbf v^* - \mathbf v_\pi)$$
反复迭代：
$$\mathbf v^* - \mathbf v_\pi \ge \gamma^n P_\pi^n(\mathbf v^* - \mathbf v_\pi) \to 0\ (\text{因 }\gamma<1, P_\pi^n \le \mathbf 1)$$
$\square$

### 贪心最优策略

> **Theorem 3.5 (Greedy Optimal Policy)**：存在**确定性**贪心策略
> $$\pi^*(a|s) = \mathbb 1[a = a^*(s)],\quad a^*(s) = \arg\max_a q^*(s,a)$$
> 是 BOE 的最优解。其中 $q^*(s,a) = \sum_r p(r|s,a)r + \gamma \sum_{s'} p(s'|s,a) v^*(s')$。

证明：把 BOE 写成 $v^*(s) = \max_{\pi(s)} \sum_a \pi(a|s) q^*(s,a)$，由 §3.3.1 的辅助引理，最优 $\pi(s)$ 选 $a^*$ 全权。

**两个重要性质**：
- **最优策略不唯一**：可能多个甚至无穷多（例：在两个 $q^*$ 相同的动作间任意混合都最优）；但 $\mathbf v^*$ **唯一**
- **可随机也可确定**：但**必存在**确定性贪心解 — 这是后续算法只学确定性策略也能找到最优的理论保证

## 3.5 影响最优策略的因素

BOE 中可调参数：① 立即奖励 $r$；② 折扣率 $\gamma$；③ 模型 $p(s'|s,a), p(r|s,a)$。
本节用 5×5 grid 演示前两类的影响。

### Baseline（书 Figure 3.4a）
$r_{\text{boundary}} = r_{\text{forbidden}} = -1, r_{\text{target}} = 1, r_{\text{other}} = 0, \gamma = 0.9$。

- agent **敢冒险穿过禁区**——长期收益更高（远视）
- 状态值"梯度"：离目标越近值越大（10.0 在目标）
- 从 (row=4, col=1) 出发：穿过禁区的轨迹比绕远路 cumulative reward 更高

### 减小 $\gamma$（Figure 3.4b, c）
- $\gamma = 0.5$：agent 变保守，**绕远路避开禁区**
- $\gamma = 0$：极端短视——只看立即奖励 → agent 可能根本到达不了目标（状态值多为 0）

### 改变奖励：增大禁区惩罚（Figure 3.4d）
- $r_{\text{forbidden}}: -1 \to -10$ → agent 严格避开禁区（即便 $\gamma=0.9$）

### 仿射不变性 (Affine Invariance)

> **Theorem 3.6 (Optimal Policy Invariance)**：若所有奖励作仿射变换 $r \to \alpha r + \beta$（$\alpha>0$），则新最优状态值为
> $$\mathbf v' = \alpha \mathbf v^* + \frac{\beta}{1-\gamma} \mathbf 1$$
> **最优策略保持不变**。

**证明**：变换后 $\mathbf r_\pi \to \alpha \mathbf r_\pi + \beta \mathbf 1$，新 BOE：
$$\mathbf v' = \max_\pi(\alpha \mathbf r_\pi + \beta \mathbf 1 + \gamma P_\pi \mathbf v')$$
猜解 $\mathbf v' = \alpha \mathbf v^* + c \mathbf 1$，代入：
$$\alpha \mathbf v^* + c \mathbf 1 = \max_\pi(\alpha \mathbf r_\pi + \beta \mathbf 1 + \gamma P_\pi (\alpha \mathbf v^* + c \mathbf 1))$$
利用 $P_\pi \mathbf 1 = \mathbf 1$：
$$\alpha \mathbf v^* + c \mathbf 1 = \alpha \max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v^*) + (\beta + c\gamma)\mathbf 1 = \alpha \mathbf v^* + (\beta + c\gamma)\mathbf 1$$
$\Rightarrow c = \beta + c\gamma \Rightarrow c = \frac{\beta}{1-\gamma}$。
由于 $\arg\max$ 对加常向量 $c\mathbf 1$ 不敏感（每个 $\pi$ 同加），$\pi^*$ 不变。$\square$

### 避免无意义绕路（关键澄清）

**疑问**：$r_{\text{other}} = 0$ 是否会让 agent 在到达目标前乱绕？是否要额外加 $-1$ 惩罚每步？

**答案：不需要**——折扣率 $\gamma$ 已经自动惩罚长轨迹。

**2×2 反例（书 Figure 3.5）**：目标在右下 $s_4$。
- 直达策略（$s_2 \to s_4$）：从 $s_2$ 出发 $\text{return} = 1 + \gamma + \gamma^2 + \cdots = \frac{1}{1-\gamma} = 10$
- 绕路策略（$s_2 \to s_1 \to s_3 \to s_4$）：$\text{return} = 0 + \gamma\cdot 0 + \gamma^2\cdot 1 + \gamma^3\cdot 1 + \cdots = \frac{\gamma^2}{1-\gamma} = 8.1$

直达 > 绕路，**虽然每步立即奖励都是 $0$**。

**误解的根源**：以为"加 $-1$ 防绕路"是必需的——但这只是 $r \to r + (-1)$ 的仿射变换，由 Theorem 3.6 最优策略不变；$\gamma$ 已经在做这件事。

## 3.7 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| 最优策略的定义？ | 状态值 ≥ 任意其他策略；该定义仅在表格型 RL 下严格，函数近似时需别的度量（第 8/9 章） |
| 为什么 BOE 重要？ | 它同时刻画 $\mathbf v^*$ 与 $\pi^*$ |
| BOE 是 Bellman 方程吗？ | 是——是策略恰好是 $\pi^*$ 的特殊 Bellman 方程 |
| BOE 解唯一吗？ | $\mathbf v^*$ 唯一；$\pi^*$ 不一定（多个最优策略可有相同 $\mathbf v^*$） |
| BOE 的关键性质？ | 右侧 $f$ 是 $\gamma$-压缩映射（在 $\|\cdot\|_\infty$ 下） |
| 最优策略存在吗？ | 存在 |
| 最优策略唯一吗？ | 不一定 |
| 最优策略随机/确定？ | 都可能；但**必存在**确定性贪心解 |
| 如何获得最优策略？ | 迭代 BOE（即 Value Iteration，第 4 章实现） |
| 降低 $\gamma$ 的影响？ | 短视；不敢冒险 |
| $\gamma = 0$ 呢？ | 极端短视，只看立即奖励 |
| 所有奖励同时加常数？ | 状态值平移 $\frac{\beta}{1-\gamma}$；最优策略不变 |
| 需要每步加 $-1$ 防绕路吗？ | 不需要——$\gamma$ 自动惩罚长轨迹；加 $-1$ 是仿射变换不改 $\pi^*$ |

## 🧠 公式速查

| 名称 | 公式 |
| --- | --- |
| BOE（标量） | $v(s) = \max_\pi \sum_a \pi(a\|s)[\sum_r p(r\|s,a) r + \gamma \sum_{s'} p(s'\|s,a) v(s')]$ |
| BOE（矩阵） | $\mathbf v = \max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v) = f(\mathbf v)$ |
| 内部最优形式 | $v(s) = \max_a q(s,a)$ |
| 压缩性 | $\|f(\mathbf v_1) - f(\mathbf v_2)\|_\infty \le \gamma \|\mathbf v_1 - \mathbf v_2\|_\infty$ |
| 收敛速率 | $\|\mathbf v^* - \mathbf v_n\|_\infty \le \frac{\gamma^n}{1-\gamma}\|\mathbf v_1 - \mathbf v_0\|_\infty$ |
| 迭代算法 | $\mathbf v_{k+1} = \max_\pi(\mathbf r_\pi + \gamma P_\pi \mathbf v_k)$ |
| 贪心最优策略 | $a^*(s) = \arg\max_a q^*(s,a)$ |
| 仿射不变性 | $r \to \alpha r + \beta \Rightarrow \mathbf v' = \alpha \mathbf v^* + \frac{\beta}{1-\gamma}\mathbf 1$；$\pi^*$ 不变 |

## 🔗 相关
- 上一章：[[Chapter 2 - State Values and Bellman Equation]]
- 下一章：[[Chapter 4 - Value Iteration and Policy Iteration]]
- 返回：[[Home]]
