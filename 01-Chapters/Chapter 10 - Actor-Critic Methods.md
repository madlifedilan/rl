---
title: 第 10 章 · Actor-Critic 方法
chapter: 10
tags: [chapter, actor-critic, a2c, dpg, ddpg, importance-sampling, off-policy, advantage-function]
---

# 第 10 章 · Actor-Critic 方法

> **Actor-Critic** = 把 **policy-based**（actor 更新策略）与 **value-based**（critic 评估 $q$ 或 $v$）结合的统一框架。它本质上仍是策略梯度方法，是 [[Chapter 9 - Policy Gradient Methods|REINFORCE]] 的扩展——把 MC 估计 $q$ 换成 TD 估计 + baseline。

## 10.0 本章在书中的位置

| 范式 | 章 |
| --- | --- |
| value-based + 表格 | Ch 5, 7 |
| value-based + 函数 | Ch 8 |
| policy-based + 函数 | Ch 9 |
| **policy-based + value-based** | **Ch 10（本章）** |

> **Why combine?** REINFORCE 的方差大（MC 估 $q$）；value-based 的策略表达能力有限（贪心）。AC 取两者之长：critic 用 TD 降方差，actor 直接学策略。

## 10.1 最简单的 Actor-Critic (QAC)

回顾 REINFORCE 的随机梯度上升：
$$\theta_{t+1} = \theta_t + \alpha\,\nabla_\theta \ln\pi(a_t|s_t, \theta_t)\,q_t(s_t, a_t)$$

**$q_t$ 怎么估？两种选择**：
- **MC 估计**（episode 完整回报）→ REINFORCE
- **TD 估计**（用 critic 网络 $q(s,a;w)$）→ **Actor-Critic**

### Q Actor-Critic (QAC, Algorithm 10.1)

```
Input: π(a|s, θ_0), q(s, a, w_0), learning rates α_θ, α_w
Goal: maximize J(θ)

At time step t (each episode):
    # 采样
    a_t ~ π(·|s_t, θ_t)
    Observe r_{t+1}, s_{t+1}
    a_{t+1} ~ π(·|s_{t+1}, θ_t)

    # === Critic (Sarsa with FA) ===
    δ_t = r_{t+1} + γ q(s_{t+1}, a_{t+1}, w_t) - q(s_t, a_t, w_t)
    w_{t+1} ← w_t + α_w · δ_t · ∇_w q(s_t, a_t, w_t)

    # === Actor (policy gradient) ===
    θ_{t+1} ← θ_t + α_θ · ∇_θ ln π(a_t|s_t, θ_t) · q(s_t, a_t, w_t)
```

- **Critic** = Sarsa with FA（评估 $q$）
- **Actor** = 策略梯度（用 critic 给出的 $q$）

> 💡 简单但揭示了 AC 的核心思想；很多高阶算法都是它的扩展。

## 10.2 Advantage Actor-Critic (A2C)

### 10.2.1 Baseline 不变性

> **关键性质**：策略梯度对任意 baseline $b(S)$ 不变！
> $$\mathbb E[\nabla \ln \pi \cdot q_\pi] = \mathbb E[\nabla \ln \pi \cdot (q_\pi - b(S))]$$

**证明**：只需证 $\mathbb E[\nabla\ln\pi(A|S,\theta)\, b(S)] = 0$。
$$\begin{aligned}
\mathbb E[\nabla\ln\pi \cdot b(S)] &= \sum_s \eta(s)\,b(s) \sum_a \pi(a|s)\,\nabla \ln\pi(a|s)\\
&= \sum_s \eta(s)\,b(s) \sum_a \nabla\pi(a|s)\quad (\text{用 log trick 反过来})\\
&= \sum_s \eta(s)\,b(s)\,\nabla\Bigl(\sum_a \pi(a|s)\Bigr)\\
&= \sum_s \eta(s)\,b(s)\,\nabla 1 = 0
\end{aligned}$$
$\square$

### 为什么 baseline 有用？

虽然**期望**不变，但**方差**会变——选好 baseline 可降方差，从而降低梯度估计噪声、加速收敛。

**为什么方差重要？** 我们用样本估计 $\mathbb E[X]$，若 $\text{Var}(X)$ 大，单样本远离真值的概率高，更新步噪声大。

### 最优 baseline

定义 $X(S,A) = \nabla_\theta \ln\pi(A|S,\theta)[q_\pi(S,A) - b(S)]$。
最小化 $\text{tr}\,\text{Var}(X)$ 关于 $b(s)$ 求导（书 Box 10.1）：
$$\boxed{b^*(s) = \frac{\mathbb E_{A\sim\pi}\bigl[\|\nabla_\theta \ln\pi(A|s,\theta)\|^2\, q_\pi(s, A)\bigr]}{\mathbb E_{A\sim\pi}\bigl[\|\nabla_\theta \ln\pi(A|s,\theta)\|^2\bigr]}}$$

但太复杂。**次优但实用**：去掉权重 $\|\nabla\ln\pi\|^2$ →
$$b^\dagger(s) = \mathbb E_A[q_\pi(s, A)] = v_\pi(s)$$
**——状态值！** 这是大多数实现采用的 baseline。

### 10.2.2 A2C 算法

$$\theta_{t+1} = \theta_t + \alpha_\theta\,\nabla_\theta \ln\pi(a_t|s_t, \theta_t)\underbrace{[q_t(s_t, a_t) - v_t(s_t)]}_{A_t = \text{advantage}}$$

**Advantage 函数**：
$$\boxed{A_\pi(s, a) \triangleq q_\pi(s, a) - v_\pi(s)}$$

- 反映动作 $a$ 相对 $\pi$ 平均水平的**优势**
- 正/负值代表"优于/劣于平均" → 直接告诉 actor 该多/少做这个动作
- 选动作时只关心**相对**价值，不关心绝对值

### TD 误差近似 Advantage

注意到（用 $q$ 的 Bellman 表达）：
$$q_\pi(s_t, a_t) - v_\pi(s_t) = \mathbb E[R_{t+1} + \gamma v_\pi(S_{t+1}) - v_\pi(s_t)\mid s_t, a_t]$$

所以可用**单样本 TD 误差**近似：
$$\boxed{\delta_t \triangleq r_{t+1} + \gamma v_t(s_{t+1}) - v_t(s_t)}$$

**优点**：只需维护**一个** value 网络 $v(s, w)$ —— 而不是同时学 $q$ 和 $v$！

### A2C 完整伪代码（Algorithm 10.2）

```
Input: π(a|s, θ_0), v(s, w_0), learning rates α_θ, α_w
Goal: maximize J(θ)

At time step t:
    # 采样
    a_t ~ π(·|s_t, θ_t)
    Observe r_{t+1}, s_{t+1}

    # === TD error (advantage estimate) ===
    δ_t = r_{t+1} + γ v(s_{t+1}, w_t) - v(s_t, w_t)

    # === Critic ===
    w_{t+1} ← w_t + α_w · δ_t · ∇_w v(s_t, w_t)

    # === Actor ===
    θ_{t+1} ← θ_t + α_θ · δ_t · ∇_θ ln π(a_t|s_t, θ_t)
```

> 💡 $\pi(\theta)$ 是随机策略，**自带探索性** — 不需 $\varepsilon$-greedy。
>
> **A3C** (Asynchronous Advantage Actor-Critic) = A2C 异步并行变体 (Mnih et al., 2016)，多个 worker 共享参数，去相关化、加速训练。

## 10.3 Off-Policy Actor-Critic

REINFORCE / QAC / A2C 都是 on-policy（策略梯度期望要求 $A \sim \pi$）。要用 **行为策略 $\beta \ne \pi$** 生成的样本，需 **重要性采样 (Importance Sampling, IS)**。

### 10.3.1 重要性采样

要估 $\mathbb E_{X\sim p_0}[X]$，但样本来自 $p_1$。引入比例修正：
$$\mathbb E_{X\sim p_0}[X] = \sum_x p_0(x) x = \sum_x p_1(x)\,\frac{p_0(x)}{p_1(x)}\,x = \mathbb E_{X\sim p_1}\Bigl[\underbrace{\frac{p_0(x)}{p_1(x)}}_{\text{IS weight}}\,x\Bigr]$$

**估计**：
$$\mathbb E_{X\sim p_0}[X] \approx \frac{1}{n}\sum_{i=1}^n \frac{p_0(x_i)}{p_1(x_i)}\,x_i,\quad x_i \sim p_1$$

### IS 直观示例

$X \in \{+1, -1\}$；$p_0$ 均匀（$\mathbb E_{p_0}[X] = 0$）；$p_1(X=+1) = 0.8$（$\mathbb E_{p_1}[X] = 0.6$）。
- 朴素平均（用 $p_1$ 的样本算）→ 收敛到 0.6（**错**）
- IS 加权平均 → 收敛到 0（**对**）

**IS 有效的前提**：
$$\boxed{p_1(x) > 0\ \text{whenever}\ p_0(x) > 0}$$
否则 $p_0(x)/p_1(x)$ 没定义（除零）。

**问题**：若 $p_1$ 与 $p_0$ 差异很大，IS 权重的**方差**会很大。

### 10.3.2 Off-policy 策略梯度定理

目标：用 $\beta$ 的样本学最优 $\pi$，metric $J(\theta) = \mathbb E_{S\sim d_\beta}[v_\pi(S)]$（注意是 $\beta$ 的状态分布）。

> **Theorem 10.1 (Off-policy PG Theorem)**：
> $$\nabla_\theta J(\theta) = \mathbb E_{S\sim \rho,\, A\sim \beta}\Bigl[\frac{\pi(A|S, \theta)}{\beta(A|S)}\,\nabla_\theta \ln\pi(A|S, \theta)\,q_\pi(S, A)\Bigr]$$

与 on-policy 版的两个差异：
- 多了**重要性权重** $\pi/\beta$
- $A \sim \beta$ 而非 $\pi$（所以可以用 $\beta$ 采到的 $a$）

### 10.3.3 Off-Policy A2C 算法 (Algorithm 10.3)

```
Input: target π(θ), behavior β, critic v(w)
At time step t:
    a_t ~ β(·|s_t)
    Observe r_{t+1}, s_{t+1}

    # IS weight
    ρ_t = π(a_t|s_t, θ_t) / β(a_t|s_t)

    # TD error
    δ_t = r_{t+1} + γ v(s_{t+1}, w_t) - v(s_t, w_t)

    # === Critic ===
    w_{t+1} ← w_t + α_w · ρ_t · δ_t · ∇_w v(s_t, w_t)

    # === Actor ===
    θ_{t+1} ← θ_t + α_θ · ρ_t · δ_t · ∇_θ ln π(a_t|s_t, θ_t)
```

> 💡 与 A2C 几乎相同，只是 actor + critic 都加 IS 权重 $\rho_t$。**IS 不只用于 actor，也用于 critic**——因为 critic 也评估 $\pi$ 不是 $\beta$。

## 10.4 Deterministic Actor-Critic (DPG / DDPG)

前面所有策略都是**随机**的（要求 $\pi(a|s) > 0$，softmax/Gauss 等）。本节用 **确定性策略** $a = \mu(s, \theta)$。

> **重要性**：
> 1. **天然 off-policy**（梯度公式不含动作随机变量）
> 2. 可处理 **连续动作空间**（不必 $\arg\max_a$）
> 3. DDPG (Lillicrap et al., 2015) 在连续控制上大放异彩

### 10.4.1 确定性策略梯度定理

> **Theorem 10.2 (DPG)**：
> $$\boxed{\nabla_\theta J(\theta) = \mathbb E_{S\sim \eta}\bigl[\nabla_\theta \mu(S)\cdot (\nabla_a q_\mu(S, a))|_{a = \mu(S)}\bigr]}$$

**关键观察**：
- 梯度中 **不含动作随机变量 $A$**！
- 不需要按 $\pi$ 采动作 → **天然 off-policy**
- 用**链式法则**：$\nabla_\theta q_\mu(s, \mu(s)) = \nabla_\theta \mu(s) \cdot \nabla_a q_\mu(s, a)|_{a=\mu(s)}$
  - $\nabla_\theta \mu(s)$：策略输出对参数的雅可比
  - $\nabla_a q$：值函数对动作的梯度（推动 $\mu$ 朝高 $q$ 的方向走）

证明思路与 9.3 类似（Kronecker 积技巧），分别对 discounted (Theorem 10.3) 和 undiscounted (Theorem 10.4) metric 推导。

### 10.4.2 DPG 算法 (Algorithm 10.4)

```
Input: deterministic policy μ(s, θ), critic q(s, a, w), behavior β
At time step t:
    a_t ~ β(·|s_t)               # 行为策略 (常 = μ + noise，或纯随机)
    Observe r_{t+1}, s_{t+1}

    # TD error (用 μ 计算下一动作)
    δ_t = r_{t+1} + γ q(s_{t+1}, μ(s_{t+1}, θ_t), w_t) - q(s_t, a_t, w_t)

    # === Critic (off-policy) ===
    w_{t+1} ← w_t + α_w · δ_t · ∇_w q(s_t, a_t, w_t)

    # === Actor (不需 IS！) ===
    θ_{t+1} ← θ_t + α_θ · ∇_θ μ(s_t, θ_t) · ∇_a q(s_t, a, w_t)|_{a=μ(s_t)}
```

**特点**：
- **Actor 不需 IS**——梯度公式不依赖采样动作分布
- **Critic 也是 off-policy** —— 因为下一步动作用 $\mu(s_{t+1})$ 而非 $\beta$
- $q(s, a, w)$ 可用线性或 NN（**DDPG** = Deep DPG，用 NN）
- 行为策略 $\beta$ 常取 $\mu$ 加噪声（如高斯/Ornstein-Uhlenbeck）：探索 + 接近 target

> 💡 **DDPG 的延伸**：TD3 (Twin Delayed DDPG) 用双 Q 网络降高估偏差 + 延迟 actor 更新。

## 10.5 总结

| 算法 | $q$ / $v$ 估计 | On/Off-policy | 策略类型 | 备注 |
| --- | --- | --- | --- | --- |
| REINFORCE | MC | on | 随机 | 第 9 章 |
| QAC | TD (Sarsa) | on | 随机 | §10.1 |
| A2C | TD + baseline ($v$) | on | 随机 | §10.2，**主力** |
| Off-policy A2C | TD + baseline + IS | off | 随机 | §10.3 |
| **DPG / DDPG** | TD ($q$) | **off (天然)** | **确定** | §10.4，连续控制 |

**现代延伸**（书末提及）：
- **TRPO / PPO**：策略更新加 KL 约束 / 截断 IS 权重，控制单步更新幅度
- **SAC** (Soft Actor-Critic)：最大熵 RL，鼓励多样性
- **TD3**：DDPG 改进
- **多智能体 RL、模型基 RL、分布式 RL** ...

## 10.6 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| AC 与 PG 关系？ | AC **就是** PG；只是 critic 用 TD + FA 估 $q$（而非 MC） |
| 为啥要加 baseline？ | 不改变梯度但**降方差** → 更稳定快速 |
| 为何 $v_\pi$ 是常用 baseline？ | 是 $q_\pi$ 的最佳无权重投影；公式最简 |
| Advantage 与 TD error 关系？ | TD error 是 advantage 的单样本估计 |
| IS 只能用于 PG 吗？ | 否；value-based 也可用（如 off-policy critic） |
| IS 何时失效？ | $\beta$ 在 $\pi$ 支撑集上为 0；或 $\pi/\beta$ 方差过大 |
| 为什么 off-policy A2C 的 critic 也要 IS？ | critic 也要估 $\pi$（不是 $\beta$）的价值 |
| DPG 为何天然 off-policy？ | 梯度不含动作随机变量；不需从 $\pi$ 采动作 |
| DPG 如何处理连续动作？ | 直接 $\nabla_a q$ 给 actor 方向，无需 argmax |

## 🧠 速查

| 算法 | 关键公式 |
| --- | --- |
| QAC | actor：$\theta \leftarrow \theta + \alpha_\theta \nabla\ln\pi \cdot q(s,a,w)$；critic：Sarsa |
| A2C | $\delta_t = r + \gamma v(s', w) - v(s, w)$；actor: $\theta \leftarrow \theta + \alpha_\theta \delta_t \nabla\ln\pi$ |
| Baseline 不变性 | $\mathbb E[\nabla\ln\pi \cdot b(S)] = 0$ |
| 最优 baseline | $b^*(s) = \mathbb E_A[\|\nabla\ln\pi\|^2 q]/\mathbb E_A[\|\nabla\ln\pi\|^2]$ |
| 实用 baseline | $b^\dagger(s) = v_\pi(s)$ |
| IS | $\mathbb E_{p_0}[X] \approx \frac{1}{n}\sum (p_0/p_1)\, x_i$，$x_i \sim p_1$ |
| Off-policy PG | $\nabla J = \mathbb E_\beta[\tfrac{\pi}{\beta}\nabla\ln\pi \cdot q_\pi]$ |
| DPG | $\nabla J = \mathbb E[\nabla_\theta \mu(S) \cdot \nabla_a q_\mu(S,a)\|_{a=\mu(S)}]$ |

## 🔗 相关
- 上一章：[[Chapter 9 - Policy Gradient Methods]]
- 返回：[[Home]]
