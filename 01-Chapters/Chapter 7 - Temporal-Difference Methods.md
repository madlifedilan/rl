---
title: 第 7 章 · 时序差分方法 Temporal-Difference Methods
chapter: 7
tags: [chapter, td-learning, sarsa, expected-sarsa, n-step-sarsa, q-learning, on-policy, off-policy]
---

# 第 7 章 · 时序差分方法

> TD 学习是 **model-free**、**增量式 (incremental)** 方法族。在 [[Chapter 6 - Stochastic Approximation|第 6 章]] 准备下，**TD 算法本质上就是用 SA 解 Bellman/BOE 方程**——TD = Bellman 方程的 RM 实现。
> 本章按"学什么"组织：状态值 → 动作值 (Sarsa) → 多步扩展 (n-step) → 最优动作值 (Q-learning) → 统一视角。

## 7.0 本章在书中的位置

- 第 5 章 MC：episode 结束后才能更新（**non-incremental**）
- 第 6 章 SA：增量更新的数学基础
- **第 7 章（本章）**：把 SA 思想用于 Bellman 方程 → 一系列增量算法
- 第 8 章：把表格 $q$ 换成函数 $q(s,a;\theta)$

## 7.1 TD 学习：状态值

### 算法

给定策略 $\pi$ 与样本流 $(s_0, r_1, s_1, \dots, s_t, r_{t+1}, s_{t+1}, \dots)$：

$$\boxed{v_{t+1}(s_t) = v_t(s_t) - \alpha_t(s_t)\bigl[v_t(s_t) - (r_{t+1} + \gamma v_t(s_{t+1}))\bigr]}$$
$$v_{t+1}(s) = v_t(s),\quad \forall s \ne s_t$$

> ⚠️ 只有**访问到的状态 $s_t$ 才更新**，其余保持不变。第二行数学上必不可少。

### 推导：用 RM 算法解 Bellman 方程（Box 7.1）

把 Bellman 方程改写为 **Bellman 期望方程**：
$$v_\pi(s) = \mathbb E[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s]$$

定义
$$g(v_\pi(s_t)) \triangleq v_\pi(s_t) - \mathbb E[R_{t+1} + \gamma v_\pi(S_{t+1}) | S_t = s_t]$$
则 $g(v_\pi) = 0 \iff$ Bellman 方程。

我们能拿到**带噪观测**（用具体样本替换期望）：
$$\tilde g(v_\pi(s_t), \eta_t) = v_\pi(s_t) - [r_{t+1} + \gamma v_\pi(s_{t+1})]$$
噪声 $\eta_t = \mathbb E[\cdot|s_t] - [r_{t+1} + \gamma v_\pi(s_{t+1})]$，零均值。

应用 RM：
$$v_{t+1}(s_t) = v_t(s_t) - \alpha_t(s_t)\bigl(v_t(s_t) - [r_{t+1} + \gamma v_\pi(s_{t+1})]\bigr)$$

把右侧的真值 $v_\pi(s_{t+1})$ 换为**当前估计** $v_t(s_{t+1})$ → 即 TD 算法。这种"用估计去估计"是 **bootstrapping**，但仍能收敛（Theorem 7.1）。

### 7.1.2 关键概念：TD Target 与 TD Error

把 TD 公式分解：
$$v_{t+1}(s_t) = \underbrace{v_t(s_t)}_{\text{current}} - \alpha_t(s_t) \cdot \underbrace{\bigl[v_t(s_t) - \underbrace{(r_{t+1} + \gamma v_t(s_{t+1}))}_{\bar v_t\ (\text{TD target})}\bigr]}_{\delta_t\ (\text{TD error})}$$

**TD target $\bar v_t$**：算法尝试把 $v_t(s_t)$ 拉近的值。两边减 $\bar v_t$：
$$|v_{t+1}(s_t) - \bar v_t| = |1 - \alpha_t(s_t)| \cdot |v_t(s_t) - \bar v_t|$$
若 $0 < \alpha_t(s_t) \le 1$：$|v_{t+1}(s_t) - \bar v_t| < |v_t(s_t) - \bar v_t|$ → 单步距离严格减小。

**TD error $\delta_t$**：
- 反映**两个时间步的差异**（故名 temporal-difference）
- 当 $v_t = v_\pi$ 时 $\mathbb E[\delta_t|s_t] = 0$ —— 也反映**估计与真值的差异**
- 抽象上是 **innovation（创新量）**——新经验带来的新信息（与 Kalman 滤波类比）

### TD vs MC 对比

| | **TD 学习** | **MC 学习** |
| --- | --- | --- |
| **更新方式** | 增量；每个样本立即更新 | 非增量；必须等整个 episode 结束 |
| **任务类型** | 可处理 episodic 与 continuing | 只能处理 episodic |
| **Bootstrapping** | **是**（依赖前一个估计 $v_t(s_{t+1})$）→ 需初值猜测 | **否**（直接采样回报） |
| **方差** | 低（只用 $R_{t+1}, S_{t+1}$ 等少量 RV） | 高（整个 episode 累计） |
| **偏差** | 高（bootstrapping 引入；初值依赖） | 低（直接采样均值估计） |
| **在线/离线** | 可在线 | 通常需 episode 完结 |
| **持续任务** | 可处理 | 不能 |

### 7.1.3 收敛

> **Theorem 7.1**：给定 $\pi$，$v_t(s) \to v_\pi(s)$ a.s.，对所有 $s$ —— 若
> 1. $\sum_t \alpha_t(s) = \infty$ 且 $\sum_t \alpha_t^2(s) < \infty$
> 2. 每个 $s$ 被访问无穷多次

**证明思路**（Box 7.2）：写 $\Delta_t(s) = v_t(s) - v_\pi(s)$，
$$\Delta_{t+1}(s) = (1-\alpha_t(s))\Delta_t(s) + \alpha_t(s)\eta_t(s)$$
其中 $\eta_t(s) = r_{t+1} + \gamma v_t(s_{t+1}) - [r_\pi(s) + \gamma \sum_{s'} p_\pi(s'|s)v_\pi(s')]$。
验证 [[Chapter 6 - Stochastic Approximation|Theorem 6.3]] 的条件（关键：证 $|\mathbb E[\eta_t(s)|\mathcal H_t]| \le \gamma \|\Delta_t\|_\infty$ 的**压缩性**）→ 收敛。

实践中常用**小常数学习率** $\alpha_t \equiv \alpha$（虽不严格满足条件 1，但在期望意义上仍收敛，且能跟踪非平稳变化）。

## 7.2 TD 学习：动作值 (Sarsa)

### 算法

给定样本 $(s_0, a_0, r_1, s_1, a_1, \dots)$：
$$\boxed{q_{t+1}(s_t, a_t) = q_t(s_t, a_t) - \alpha_t(s_t, a_t)\bigl[q_t(s_t, a_t) - (r_{t+1} + \gamma q_t(s_{t+1}, a_{t+1}))\bigr]}$$
$$q_{t+1}(s, a) = q_t(s, a),\quad \forall (s,a) \ne (s_t, a_t)$$

> **Sarsa = State-Action-Reward-State-Action**：每次迭代需要这 5 元组 $(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})$ 样本。

### 数学含义
Sarsa 是解 **动作值 Bellman 方程**的 SA 算法：
$$q_\pi(s,a) = \mathbb E[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid S_t=s, A_t=a]$$

证明同 §7.1：把上式右边期望换成单样本即得 Sarsa 公式。

### 收敛
> **Theorem 7.2**：$q_t(s,a) \to q_\pi(s,a)$ a.s.，若步长条件 + 每个 $(s,a)$ 被访问无穷多次。

### 7.2.2 用 Sarsa 学最优策略

> 思路：把 Sarsa 当作 PI 的 PE 步，但**不等评估收敛**就做策略改进——典型 **GPI**。

**伪代码（Algorithm 7.1）**：
```
Input: α > 0, ε ∈ (0,1), γ ∈ (0,1)
Initialize: q_0(s,a) ← 0 for all (s,a)
            π_0 ← ε-greedy(q_0)

For each episode (起始 s_0, terminal: target):
    a_0 ← sample from π_0(·|s_0)
    For t = 0, 1, 2, ... while s_t is not target:
        # 1. 与环境交互
        Take a_t, observe r_{t+1}, s_{t+1}
        a_{t+1} ← sample from π_t(·|s_{t+1})

        # 2. Sarsa update
        q_{t+1}(s_t,a_t) ← q_t(s_t,a_t) - α[q_t(s_t,a_t)
                                            - (r_{t+1} + γ q_t(s_{t+1},a_{t+1}))]
        q_{t+1}(s,a) ← q_t(s,a) for (s,a) ≠ (s_t,a_t)

        # 3. Policy improvement (在 s_t 上 ε-greedy)
        a* ← argmax_a q_{t+1}(s_t, a)
        π_{t+1}(a|s_t) ← 1 - ε(|A|-1)/|A|  if a = a*
                        ε/|A|              otherwise

        s_t ← s_{t+1}, a_t ← a_{t+1}
```

### 7.2.3 仿真示例（书 Figure 7.2）

5×5 grid，目标在右下，起点固定为左上。
- 奖励：$r_{\text{target}}=0, r_{\text{forbidden}}=r_{\text{boundary}}=-10, r_{\text{other}}=-1$
- $\alpha = 0.1$，$\varepsilon = 0.1$，$q_0 = 0$，$\pi_0$ 均匀

**观察**：
- **总奖励**逐 episode 上升（最初负值大，越来越接近 0）
- **episode 长度**逐渐缩短
- **偶尔暴增**（如第 460 episode）：$\varepsilon$-greedy 偶尔选非最优动作 → **解法**：$\varepsilon$-decay
- 远离目标路径的状态可能未被充分探索 → 找到 **"路径最优"** 而非**"全图最优"**（只优化起点到目标的路径，对其他起点未必最优）

### Expected Sarsa (Box 7.4)

$$q_{t+1}(s_t, a_t) = q_t(s_t, a_t) - \alpha_t[q_t(s_t, a_t) - (r_{t+1} + \gamma\, \mathbb E_a[q_t(s_{t+1}, A)])]$$

其中
$$\mathbb E_a[q_t(s_{t+1}, A)] = \sum_a \pi_t(a|s_{t+1})\, q_t(s_{t+1}, a) \triangleq v_t(s_{t+1})$$

**特点**：
- TD 目标用**期望**而非单样本 → **方差更低**
- 随机变量：从 $\{s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1}\}$ 减到 $\{s_t, a_t, r_{t+1}, s_{t+1}\}$
- 解的是 $q_\pi(s,a) = \mathbb E[R_{t+1} + \gamma\, \mathbb E[q_\pi(S_{t+1}, A_{t+1})|S_{t+1}] | s,a]$，即 $q_\pi(s,a) = \mathbb E[R_{t+1} + \gamma v_\pi(S_{t+1})|s,a]$，仍是 Bellman 方程
- 代价：每步要遍历 $a$ 计算期望（多了一点计算）

## 7.3 n-step Sarsa

回报的**不同分解形式**（书 §7.3）：
$$\begin{aligned}
G_t^{(1)} &= R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) &&\text{(Sarsa)}\\
G_t^{(2)} &= R_{t+1} + \gamma R_{t+2} + \gamma^2 q_\pi(S_{t+2}, A_{t+2}) \\
G_t^{(n)} &= R_{t+1} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n q_\pi(S_{t+n}, A_{t+n}) &&\text{(n-step Sarsa)}\\
G_t^{(\infty)} &= R_{t+1} + \gamma R_{t+2} + \dots &&\text{(MC)}
\end{aligned}$$

**关键事实**：$G_t = G_t^{(1)} = G_t^{(n)} = G_t^{(\infty)}$（仅是 $G_t$ 的不同分解，**真实值相同**）。
但**用单样本估计时差异**：bootstrap 量越多（小 $n$）→ 偏差大方差小；越接近完整回报（大 $n$）→ 偏差小方差大。

**n-step Sarsa 算法**：
$$q_{t+n}(s_t, a_t) = q_{t+n-1}(s_t, a_t) - \alpha[q_{t+n-1}(s_t, a_t) - (r_{t+1} + \gamma r_{t+2} + \dots + \gamma^n q_{t+n-1}(s_{t+n}, a_{t+n}))]$$

> ⚠️ 需等到时刻 $t+n$ 才能更新 $(s_t, a_t)$ 的 $q$ 值 → 引入 **延迟**。

**$n$ 的选择（偏差-方差权衡）**：

| $n$ | 偏差 | 方差 | 速度 |
| --- | --- | --- | --- |
| 1（Sarsa） | 高 | 低 | 快 |
| 中等 | 中 | 中 | 中 |
| $\infty$（MC） | 低 | 高 | 慢 |

实践常取 $n \in [3, 10]$。

## 7.4 Q-Learning

### 算法

$$\boxed{q_{t+1}(s_t, a_t) = q_t(s_t, a_t) - \alpha_t[q_t(s_t, a_t) - (r_{t+1} + \gamma \max_a q_t(s_{t+1}, a))]}$$
$$q_{t+1}(s, a) = q_t(s, a),\quad \forall (s,a) \ne (s_t, a_t)$$

> **与 Sarsa 的关键差异**：
> - TD 目标含 $\max_a$！
> - 样本只需 $(s_t, a_t, r_{t+1}, s_{t+1})$，**不需要 $a_{t+1}$**

### 数学含义（Box 7.5）
Q-learning 解的是 **Bellman 最优方程 (BOE)**：
$$q^*(s, a) = \mathbb E[R_{t+1} + \gamma \max_a q^*(S_{t+1}, a) \mid s, a]$$

而非 Bellman 方程（Sarsa）。取两边 max 即 $v^*(s) = \max_a q^*(s,a)$ 满足 BOE → **Q-learning 直接学最优**，不必依赖外部策略改进。

### 7.4.2 On-policy vs Off-policy

每个 RL 算法都有两种策略：
- **行为策略 $\pi_b$ (behavior policy)**：生成样本的策略
- **目标策略 $\pi_T$ (target policy)**：被不断更新、收敛到最优的策略

| 类型 | 描述 | 算法 |
| --- | --- | --- |
| **On-policy** | $\pi_b = \pi_T$ | Sarsa, Expected Sarsa, n-step Sarsa, MC |
| **Off-policy** | $\pi_b \ne \pi_T$ | **Q-learning** |

#### 为什么 Sarsa 是 on-policy？
Sarsa 需要 $(s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})$，其中 $a_{t+1}$ 是 $\pi_b$ 在 $s_{t+1}$ 取的——所以被评估的策略**必须等于**采样策略 $\pi_b$。

#### 为什么 Q-learning 是 off-policy？
Q-learning 只用 $(s_t, a_t, r_{t+1}, s_{t+1})$，更新依赖 $\max_a q(s_{t+1}, a)$——**与 $\pi_b$ 无关**，所以 $\pi_b$ 可以任意。本质：它**不评估某个策略**，而是直接解 BOE。

#### Off-policy 的优势
- 可用**强探索性** $\pi_b$（甚至历史 / 他人 / 随机数据）生成数据
- 目标策略可同时是**纯贪心**——分离探索与开发
- 数据可重用（offline）

#### On/off-policy ≠ Online/offline

| | Online | Offline |
| --- | --- | --- |
| On-policy | ✓（边采边学） | ✗（数据是别的 $\pi$ 收集的） |
| Off-policy | ✓ | **✓**（独有能力） |

### 7.4.3 Q-learning 的两种实现

**On-policy 版（Algorithm 7.2）**：$\pi_b = \pi_T = $ $\varepsilon$-greedy（仍可探索）。形式同 Sarsa 但 TD target 换成 max。
```
Initialize: q_0, π_0 ← ε-greedy(q_0)
For each episode:
    For t = 0, 1, ... until target:
        a_t ← sample π_t(·|s_t)
        Observe r_{t+1}, s_{t+1}
        q_{t+1}(s_t,a_t) ← q_t - α[q_t(s_t,a_t)
                                   - (r_{t+1} + γ max_a q_t(s_{t+1},a))]
        π_{t+1} ← ε-greedy(q_{t+1}) on s_t
        s_t ← s_{t+1}
```

**Off-policy 版（Algorithm 7.3）**：$\pi_b$ 任意（如均匀），$\pi_T$ 是**纯贪心**（无须探索）。常 offline 跑——先收数据再批处理。
```
Input: pre-collected episodes generated by π_b
Initialize: q_0
For each episode {s_0,a_0,r_1,s_1,a_1,r_2,...} from π_b:
    For each step t:
        q_{t+1}(s_t,a_t) ← q_t - α[q_t(s_t,a_t)
                                   - (r_{t+1} + γ max_a q_t(s_{t+1},a))]
        π_{T,t+1}(a|s_t) ← 1 if a = argmax_a q_{t+1}(s_t,a) else 0   # 纯贪心
```

### 7.4.4 示例
- $\pi_b$ 均匀 + 100,000 步 episode → 学到最优策略（状态值 RMSE → 0）
- $\pi_b$ 越**探索**（$\varepsilon$ 越大），收敛越快——每个 $(s,a)$ 都被访问得更频繁
- 即使从 $q_0 = 100$（远离真值）也收敛，但需更多步

## 7.5 统一视角

所有动作值 TD 算法可写作：
$$q_{t+1}(s_t, a_t) = q_t(s_t, a_t) - \alpha_t[q_t(s_t, a_t) - \bar q_t]$$

差别只在 TD target $\bar q_t$：

| 算法 | TD target $\bar q_t$ | 解的方程 | On/Off |
| --- | --- | --- | --- |
| **Sarsa** | $r_{t+1} + \gamma\, q_t(s_{t+1}, a_{t+1})$ | $q_\pi = \mathbb E[R + \gamma q_\pi(S', A')]$ | On |
| **Expected Sarsa** | $r_{t+1} + \gamma \sum_a \pi(a\|s_{t+1}) q_t(s_{t+1}, a)$ | $q_\pi = \mathbb E[R + \gamma v_\pi(S')]$ | On |
| **n-step Sarsa** | $r_{t+1} + \dots + \gamma^n q_t(s_{t+n}, a_{t+n})$ | BE：$n$-step 分解 | On |
| **Q-learning** | $r_{t+1} + \gamma \max_a q_t(s_{t+1}, a)$ | **BOE**：$q^* = \mathbb E[R + \gamma \max q^*]$ | **Off** |
| **MC** ($\alpha=1$) | $r_{t+1} + \gamma r_{t+2} + \dots$ | $q_\pi = \mathbb E[G_t]$ | On |

## 7.6 总结

**TD 学习 = 用 SA 算法解 Bellman/BOE 方程**。
- 除 Q-learning 外都评估给定策略，需配合策略改进
- Q-learning 直接解 BOE，可 off-policy

**与后续章节**：
- 第 8 章：把表格 $q$ 换成函数 $q(s,a;\theta)$——TD 算法变成参数更新
- 第 10 章：引入 **importance sampling** 把 on-policy 算法转 off-policy

## 7.7 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| "TD" 是什么？ | Temporal-Difference——相邻时间步估计的差异 |
| TD vs MC 偏差/方差？ | TD：低方差高偏差（bootstrap）；MC：高方差低偏差 |
| Sarsa 名字来源？ | $(S, A, R, S', A')$ 5 元组 |
| Sarsa 如何学最优？ | 与 $\varepsilon$-greedy 策略改进交替（GPI） |
| 为什么 Sarsa 用 $\varepsilon$-greedy？ | 同时是行为策略，需探索性 |
| Expected Sarsa 的优势？ | 期望代替单样本，方差更低 |
| Q-learning 为什么 off-policy？ | 它解 BOE 不是 BE；样本不依赖 $a_{t+1}$ |
| Q-learning 一定 off-policy 实现吗？ | 否，可 on-policy（Alg 7.2）或 off-policy（Alg 7.3） |
| Off-policy 实现 Q-learning 用什么策略？ | $\pi_b$ 任意（常用探索性如均匀），$\pi_T$ 纯贪心 |
| On-policy 一定要 online 吗？ | 是 |
| Off-policy 可以 offline 吗？ | **可以**——这是它的独特能力 |
| 实践 $\alpha$ 取小常数？ | 策略一直在变，衰减 $\alpha$ 会变得太小不能跟上 |
| n-step Sarsa 选 $n$？ | 偏差-方差权衡，常 3-10 |

## 🧠 算法卡片

```
Sarsa:           q ← q - α[q - (r + γ q(s', a'))]
Expected Sarsa:  q ← q - α[q - (r + γ Σ_a π(a|s') q(s', a))]
n-step Sarsa:    q ← q - α[q - (r + γr + … + γⁿ q(s_{t+n}, a_{t+n}))]
Q-learning:      q ← q - α[q - (r + γ max_a q(s', a))]
MC (α=1):        q ← r + γr + γ²r + …
```

## 🔗 相关
- 上一章：[[Chapter 6 - Stochastic Approximation]]
- 下一章：[[Chapter 8 - Value Function Methods]]
- 返回：[[Home]]
