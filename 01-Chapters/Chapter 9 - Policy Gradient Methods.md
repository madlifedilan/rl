---
title: 第 9 章 · 策略梯度方法 Policy Gradient Methods
chapter: 9
tags: [chapter, policy-gradient, reinforce, softmax-policy, stationary-distribution]
---

# 第 9 章 · 策略梯度方法

> 本章是本书的**重大转折**：从 **value-based** 转向 **policy-based**。直接用参数化函数 $\pi(a|s, \theta)$ 表示策略，通过优化标量指标 $J(\theta)$ 找最优策略。
> **优势**：
> - 处理大 / **连续** 动作空间（softmax 输出 / 高斯输出）
> - **泛化好**——参数共享
> - 自然刻画**随机策略**
> - 样本效率高（well-trained 后只需少量样本）

## 9.0 本章在书中的位置

- Ch 8：把**值函数**从表格变函数
- **Ch 9（本章）**：把**策略**从表格变函数 —— policy-based
- Ch 10：合并两种 → Actor-Critic

> 与 value-based 算法的对比：
> | | Value-based | Policy-based |
> | --- | --- | --- |
> | 优化对象 | $v$ 或 $q$ | $\pi$ |
> | 最优定义 | $v$ 最大 | $J(\theta)$ 最大 |
> | 动作空间 | 离散（需 argmax / max） | **连续也行** |
> | 策略随机性 | $\varepsilon$-greedy 加上 | **天然随机** |

## 9.1 策略表示：从表格到函数

| 表格 | 函数 $\pi(a\|s,\theta)$ |
| --- | --- |
| 最优 = 状态值最大化 | 最优 = 标量指标最大化 |
| 更新表格条目 | 更新 $\theta$ |
| 查表读取概率 | 输入 $(s,a)$ 算出概率（如 softmax 输出） |

**基本范式**：
$$\theta_{t+1} = \theta_t + \alpha\, \nabla_\theta J(\theta_t)\quad (\text{梯度上升})$$

需解决三个问题：
1. 选哪个指标 $J(\theta)$？（§9.2）
2. 怎么算 $\nabla_\theta J$？（§9.3）
3. 怎么用样本估计梯度？（§9.4）

## 9.2 最优策略的指标

### Metric 1：平均状态值 $\bar v_\pi$
$$\bar v_\pi = \sum_s d(s)\, v_\pi(s) = \mathbb E_{S\sim d}[v_\pi(S)]$$

$d(s)$ 的选择：
- **与 $\pi$ 无关**（记为 $\bar v_\pi^0$）：
  - 均匀 $d_0(s) = 1/|\mathcal S|$
  - 只关心特定起点：$d_0(s_0) = 1$
- **与 $\pi$ 相关**（记为 $\bar v_\pi$）：取**平稳分布** $d_\pi$（频繁访问的状态权重更大）

**等价表达**（discounted）：
$$\bar v_\pi = \mathbb E\Bigl[\sum_{t=0}^\infty \gamma^t R_{t+1}\Bigr] = \mathbf d^T \mathbf v_\pi$$

### Metric 2：平均奖励 $\bar r_\pi$
$$\bar r_\pi = \sum_s d_\pi(s)\, r_\pi(s) = \mathbb E_{S\sim d_\pi}[r_\pi(S)]$$
其中 $r_\pi(s) = \sum_a \pi(a|s,\theta) r(s,a)$ 是立即奖励的期望（按当前策略）。

**等价表达**（无折扣 long-run average）：
$$\bar r_\pi = \lim_{n\to\infty}\frac{1}{n}\mathbb E\Bigl[\sum_{t=0}^{n-1} R_{t+1}\Bigr] = \mathbf d_\pi^T \mathbf r_\pi$$

证明用 **Cesaro 均值定理**（若 $a_n \to L$，则 $(a_1+\cdots+a_n)/n \to L$） + Markov 平稳性。

### 两指标的关系

> **Lemma 9.1**：折扣情形下
> $$\bar r_\pi = (1 - \gamma)\bar v_\pi$$

**证明**：用 $\mathbf v_\pi = \mathbf r_\pi + \gamma P_\pi \mathbf v_\pi$，左乘 $\mathbf d_\pi^T$：
$$\bar v_\pi = \mathbf d_\pi^T \mathbf v_\pi = \mathbf d_\pi^T \mathbf r_\pi + \gamma \mathbf d_\pi^T P_\pi \mathbf v_\pi = \bar r_\pi + \gamma \bar v_\pi$$
（用平稳性 $\mathbf d_\pi^T P_\pi = \mathbf d_\pi^T$）。重排即得。$\square$

→ **两指标的最大化等价** —— 优化哪个都行。

## 9.3 指标的梯度：策略梯度定理

### 核心结果

> **Theorem 9.1 (Policy Gradient Theorem)**：
> $$\boxed{\nabla_\theta J(\theta) = \sum_s \eta(s) \sum_a \nabla_\theta \pi(a|s, \theta)\, q_\pi(s, a) = \mathbb E_{S\sim \eta,\, A\sim \pi(\cdot|S,\theta)}\bigl[\nabla_\theta \ln \pi(A|S, \theta)\, q_\pi(S, A)\bigr]}$$

- $\eta$ 是某状态分布；不同 $J$ 对应不同 $\eta$（见 §9.3.1, §9.3.2）
- **期望形式（第二个等号）极为关键**——可用样本随机近似 → SGD

### Log-Probability Trick (Log-derivative trick)

把 $\nabla \pi \to \nabla \ln \pi$：
$$\nabla_\theta \ln \pi(a|s, \theta) = \frac{\nabla_\theta \pi(a|s,\theta)}{\pi(a|s,\theta)}$$
$$\Rightarrow \nabla_\theta \pi = \pi \cdot \nabla_\theta \ln \pi$$

代入策略梯度定理：
$$\sum_a \nabla_\theta \pi(a|s)\,q_\pi(s,a) = \sum_a \pi(a|s)\, \nabla_\theta \ln \pi(a|s)\, q_\pi(s,a) = \mathbb E_{A\sim \pi}[\nabla \ln\pi \cdot q_\pi]$$
**把和式变成期望**，便于采样估计——这是 policy gradient 算法可实现的关键。

### Softmax 策略

为保证 $\ln \pi$ 有定义，要求 $\pi(a|s, \theta) > 0$。常用 **softmax**：
$$\boxed{\pi(a|s, \theta) = \frac{e^{h(s, a, \theta)}}{\sum_{a'\in\mathcal A} e^{h(s, a', \theta)}}}$$

- $h(s, a, \theta)$ 是 **action preference**（"偏好"，可正可负）
- $h$ 由神经网络给出（输入 $(s, a)$ 或 $s$ 输出 $|\mathcal A|$ 维）
- 输出层是 **softmax 层** → 直接输出整个 $\pi(\cdot|s)$
- **总是随机策略且有探索性** ($\pi > 0$)

> 💡 softmax 的输出是平滑的，所以策略对 $\theta$ 是连续可微的——这是 PG 能算 $\nabla_\theta$ 的前提。

**连续动作**：用高斯策略 $\pi(a|s,\theta) = \mathcal N(\mu(s,\theta), \sigma(s,\theta)^2)$。

### 9.3.1 折扣情况下的梯度推导

#### Lemma 9.2（$v_\pi$ 的梯度）

> $$\nabla_\theta v_\pi(s) = \sum_{s'}\Pr_\pi(s'|s) \sum_a \nabla_\theta \pi(a|s', \theta)\,q_\pi(s', a)$$
> 其中 $\Pr_\pi(s'|s) = \sum_{k=0}^\infty \gamma^k [P_\pi^k]_{ss'} = [(I - \gamma P_\pi)^{-1}]_{ss'}$

$\Pr_\pi(s'|s)$ 是**从 $s$ 出发，按 $\pi$ 走，加权累计到 $s'$ 的折扣总转移概率**——是 $\eta$ 的来源。

**证明思路**（书 Box 9.2）：避免显式 "unrolling"，用 Kronecker 积技巧：
- $\nabla v_\pi(s) = \nabla\sum_a \pi(a|s) q_\pi(s,a)$
- 展开 $q_\pi = r_\pi + \gamma \sum_{s'} p(s'|s,a)v_\pi(s')$，得
$$\nabla v_\pi(s) = \sum_a [\nabla \pi(a|s)]q_\pi(s,a) + \gamma \sum_{s'} p_\pi(s'|s) \nabla v_\pi(s')$$
- 把上式写成大向量方程 $\nabla\mathbf v_\pi = \mathbf u + \gamma (P_\pi \otimes I_m)\nabla \mathbf v_\pi$，解得 $\nabla\mathbf v_\pi = (I - \gamma P_\pi \otimes I_m)^{-1} \mathbf u$ —— 即 Lemma 9.2 的矩阵形式。

#### Theorem 9.2（$\bar v_\pi^0$ 的梯度）

$$\nabla_\theta \bar v_\pi^0 = \mathbb E\bigl[\nabla_\theta \ln \pi(A|S, \theta)\, q_\pi(S, A)\bigr],\quad S \sim \rho_\pi$$
其中 $\rho_\pi(s) = \sum_{s'} d_0(s')\Pr_\pi(s|s')$。

#### Theorem 9.3（$\bar r_\pi, \bar v_\pi$ 在折扣情况）

$$\nabla_\theta \bar r_\pi = (1-\gamma)\nabla_\theta \bar v_\pi$$
$$\nabla_\theta \bar v_\pi \approx \sum_s d_\pi(s) \sum_a \nabla_\theta \pi(a|s, \theta)\,q_\pi(s, a) = \mathbb E_{S\sim d_\pi, A\sim \pi}[\nabla_\theta \ln \pi \cdot q_\pi]$$

> ⚠️ 折扣版是**近似**（$\gamma \to 1$ 时近似越准）。原因是严格地讲 $\nabla \bar v_\pi$ 还有一项小修正，常被忽略。

### 9.3.2 无折扣情况下的梯度

定义"差分"状态值（**average reward setting**）：
$$v_\pi(s) = \mathbb E\Bigl[\sum_{k=1}^\infty (R_{t+k} - \bar r_\pi)\,\Big|\,S_t=s\Bigr]$$

满足 **Poisson 方程**：
$$\boxed{\mathbf v_\pi = \mathbf r_\pi - \bar r_\pi \mathbf 1 + P_\pi \mathbf v_\pi}$$

直观：每步奖励减去长期均值 $\bar r_\pi$，cumulative sum 才不发散。

> **Theorem 9.4**：Poisson 方程的解为 $\mathbf v_\pi^* = (I - P_\pi + \mathbf 1\mathbf d_\pi^T)^{-1}\mathbf r_\pi$；所有解形如 $\mathbf v_\pi^* + c\mathbf 1$（不唯一，但 $\bar r_\pi$ 唯一）。

> **Theorem 9.5 (Undiscounted Gradient)**：
> $$\boxed{\nabla_\theta \bar r_\pi = \sum_s d_\pi(s)\sum_a \nabla_\theta \pi(a|s, \theta)\,q_\pi(s,a) = \mathbb E_{S\sim d_\pi, A\sim \pi}[\nabla_\theta \ln \pi \cdot q_\pi]}$$

> 💡 **无折扣版是严格等式**，比折扣版更优雅。

## 9.4 蒙特卡洛策略梯度 (REINFORCE)

### 算法

把真实梯度替换为随机梯度（每步一个 $(s_t, a_t)$ 样本）：
$$\boxed{\theta_{t+1} = \theta_t + \alpha\, \nabla_\theta \ln \pi(a_t|s_t, \theta_t)\, q_t(s_t, a_t)}$$

其中 $q_t(s_t, a_t)$ 是 $q_\pi(s_t, a_t)$ 的估计。

- 若用 **MC（episode 完整回报）** 估 $q_t = g_t$ → 即 **REINFORCE**（Williams 1992）
- 若用 TD 估 → 引出 actor-critic（Ch 10）

### 算法直观（重写为 $\nabla \pi$ 形式）

$$\theta_{t+1} = \theta_t + \alpha\,\underbrace{\frac{q_t(s_t, a_t)}{\pi(a_t|s_t, \theta_t)}}_{\beta_t}\,\nabla_\theta \pi(a_t|s_t, \theta_t)$$

由一阶 Taylor 展开（$\theta_{t+1}$ 在 $\theta_t$ 附近）：
$$\pi(a_t|s_t, \theta_{t+1}) \approx \pi(a_t|s_t, \theta_t) + (\nabla_\theta \pi)^T (\theta_{t+1} - \theta_t) = \pi(a_t|s_t,\theta_t) + \alpha\,\beta_t\,\|\nabla_\theta \pi(a_t|s_t)\|^2$$

- $\beta_t > 0$（$q_t > 0$） → $\pi(a_t|s_t)$ **增大**（**强化**该动作的概率）
- $\beta_t < 0$ → $\pi(a_t|s_t)$ **减小**（**抑制**该动作）

> 💡 这是**策略梯度的几何直观**：好的 $(s,a)$ 概率上调；差的下调。

### 探索-利用的内在平衡

$\beta_t = q_t / \pi$：
- 与 $q_t$ 成**正比**：高价值动作被强力推上 → **利用 (exploitation)**
- 与 $\pi$ 成**反比**（当 $q_t > 0$ 时）：当前概率小但还不错的动作被推上 → **探索 (exploration)**

→ **PG 内置探索-利用平衡**，不需要外加 $\varepsilon$-greedy（softmax 本身就有概率分布）。

### REINFORCE 算法 (Algorithm 9.1)

```
Input: discount γ, learning rate α, initial θ (e.g., softmax NN weights)
Goal: find optimal policy via gradient ascent on J(θ)

For each episode:
    # === 1. 按当前策略 π(θ) 采一条完整 episode ===
    s_0 ← initial; collect trajectory (s_0, a_0, r_1, s_1, a_1, ..., s_{T-1}, a_{T-1}, r_T)
    where a_t ~ π(·|s_t, θ)

    # === 2. 反向计算回报（折扣累加） ===
    G ← 0
    for t = T-1, T-2, ..., 0:
        G ← γ·G + r_{t+1}
        q_t(s_t, a_t) ← G   # MC 估计

    # === 3. 沿轨迹更新 θ ===
    for t = 0, 1, ..., T-1:
        θ ← θ + α · q_t(s_t, a_t) · ∇_θ ln π(a_t | s_t, θ)
```

### REINFORCE 样本特性
- **$S$ 理想分布**：$d_\pi$（平稳）或 $\rho_\pi$（折扣总转移）——长期行为
- **$A$ 理想分布**：$\pi(\cdot|S, \theta)$ → 所以**策略梯度天然 on-policy**
- 实际中：用一条 episode 内的所有样本（虽不严格满足理想分布，但效果好）
- **on-policy 限制**：策略一变，旧样本就过时 → 样本效率较低；Ch 10 引入 importance sampling 改成 off-policy

### REINFORCE 的高方差问题

$g_t$ 是完整 episode 回报，方差很大（同 MC）→ 梯度估计噪声大。
**解决方案**（见 Ch 10）：
- **Baseline**：减去 $b(s_t)$ 不改变期望（"variance reduction"）；最优 baseline 是 $v_\pi(s)$
- **Advantage**：用 $A(s,a) = q(s,a) - v(s)$ 替代 $q(s,a)$
- 这就是 **Actor-Critic** 的起点

## 9.5 总结

| 关键点 | 描述 |
| --- | --- |
| 范式 | value-based → policy-based |
| 优化对象 | $\pi(a\|s, \theta)$；标量指标 $J(\theta)$ |
| 核心结果 | 策略梯度定理：$\nabla J = \mathbb E[\nabla \ln\pi \cdot q_\pi]$ |
| 关键技巧 | log-derivative trick；softmax 参数化 |
| 算法 | REINFORCE = MC 估 $q$ + 梯度上升 |
| 限制 | 高方差；on-policy；样本效率较低 |

下一章 [[Chapter 10 - Actor-Critic Methods]] 把 REINFORCE 扩展为 actor-critic（加入 baseline / value critic 降方差）。

## 9.6 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| 策略梯度的核心思想？ | 定义标量 metric → 求梯度 → 梯度上升 |
| 为什么不用 value-based？ | 离散动作下 $\arg\max$ 不可微；连续动作下不可行；策略本身随机时表达更自然 |
| 最复杂的部分？ | 不同 metric 的梯度推导（折扣/无折扣） |
| 用什么 metric？ | $\bar v_\pi, \bar v_\pi^0, \bar r_\pi$ 都可（梯度形式相似） |
| 为啥梯度里有 $\ln$？ | log-derivative trick 把 $\sum_a \nabla\pi$ 变 $\mathbb E_{A\sim\pi}[\nabla\ln\pi]$，便于采样估计 |
| 为啥要研究 undiscounted？ | 无折扣下 $\bar r_\pi$ 的梯度是**严格等式**（折扣下是近似） |
| Softmax 必需吗？ | 需要随机正概率（保证 $\ln\pi$ 有定义），softmax 最常用；连续动作用高斯 |
| (9.32) 算法在做什么？ | 一个梯度上升步：根据样本 $(s_t, a_t)$ 增大或减小 $\pi(a_t\|s_t)$ |
| PG 为什么 on-policy？ | 期望要在 $A\sim\pi(\cdot\|s,\theta)$ 下；策略变即样本失效 |
| REINFORCE 高方差怎么办？ | 加 baseline（Ch 10）；引入 critic 估 $v$ 替代 MC |

## 🧠 公式速查

| 量 | 公式 |
| --- | --- |
| 平均状态值 | $\bar v_\pi = \sum_s d(s)\,v_\pi(s)$ |
| 平均奖励 | $\bar r_\pi = \sum_s d_\pi(s)\,r_\pi(s)$ |
| 关系（折扣） | $\bar r_\pi = (1-\gamma)\bar v_\pi$ |
| 策略梯度定理 | $\nabla_\theta J = \mathbb E_{S\sim\eta, A\sim\pi}[\nabla_\theta \ln\pi(A\|S,\theta)\,q_\pi(S,A)]$ |
| Log-trick | $\nabla \pi = \pi \cdot \nabla \ln \pi$ |
| Softmax | $\pi(a\|s,\theta) = e^{h(s,a,\theta)}/\sum_{a'} e^{h(s,a',\theta)}$ |
| REINFORCE | $\theta \leftarrow \theta + \alpha\,\nabla_\theta \ln\pi(a_t\|s_t,\theta)\,q_t(s_t,a_t)$ |
| Poisson 方程 | $\mathbf v_\pi = \mathbf r_\pi - \bar r_\pi\mathbf 1 + P_\pi \mathbf v_\pi$ |
| 折扣转移和 | $\Pr_\pi(s'\|s) = [(I-\gamma P_\pi)^{-1}]_{ss'}$ |

## 🔗 相关
- 上一章：[[Chapter 8 - Value Function Methods]]
- 下一章：[[Chapter 10 - Actor-Critic Methods]]
- 返回：[[Home]]
