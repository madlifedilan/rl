---
title: 第 6 章 · 随机近似 Stochastic Approximation
chapter: 6
tags: [chapter, stochastic-approximation, robbins-monro, sgd, mbgd, foundations]
---

# 第 6 章 · 随机近似 (Stochastic Approximation)

> 🛑 **Pause Button**：本章**不引入新的 RL 算法**，而是为下一章 [[Chapter 7 - Temporal-Difference Methods|TD 学习]] 铺路。
> TD 算法是 **增量式 (incremental)**，与之前 **非增量式** MC 算法风格迥异。
> 本章引入 **Robbins-Monro (RM) 算法**、**随机梯度下降 (SGD)**、**Mini-batch GD**，以及它们之间的等价关系，是后续所有增量 RL 算法的数学基础。

## 6.0 本章在书中的位置

- 第 5 章 MC：必须收齐完整 episode 才能 update（**non-incremental**）
- **第 6 章（本章）**：建立增量更新的数学基础——RM/SGD
- 第 7 章 TD：每步即可 update，是本章 SA 算法的具体实例

## 6.1 动机：增量式均值估计

非增量算法：$\bar x_n = \frac{1}{n} \sum_{i=1}^n x_i$ 必须等收齐 $n$ 个样本，才能算出均值——**等不及**。

**增量推导**：
$w_{k+1} \triangleq \frac{1}{k} \sum_{i=1}^k x_i$，则
$$w_{k+1} = \frac{1}{k}\Bigl(\sum_{i=1}^{k-1} x_i + x_k\Bigr) = \frac{1}{k}\bigl((k-1)w_k + x_k\bigr) = w_k - \frac{1}{k}(w_k - x_k)$$

**验证**：
- $w_1 = x_1$
- $w_2 = w_1 - \frac{1}{1}(w_1 - x_1) = x_1$ 然后 $w_2 = w_1 - \frac{1}{2}(...)$ → 修正后即 $(x_1+x_2)/2$
- $w_{k+1} = \bar x_k$

**一般形式**：
$$\boxed{w_{k+1} = w_k - \alpha_k (w_k - x_k)}$$

- $\alpha_k = 1/k$ → 精确均值估计
- 一般 $\alpha_k$ 时无显式解；但若 $\alpha_k$ 满足某条件仍能收敛——这就是 **RM 算法**的雏形
- 第 7 章 TD 算法形式正是 $w_{k+1} = w_k - \alpha_k(\cdot)$，把 $(\cdot)$ 换成"TD error"

## 6.2 Robbins-Monro (RM) 算法

**问题**：找 $g(w) = 0$ 的根。但
- $g$ 的解析式 **未知**（如黑箱、神经网络）
- 仅能获得**带噪观测** $\tilde g(w, \eta) = g(w) + \eta$，其中 $\eta$ 是观测噪声

**RM 算法**：
$$\boxed{w_{k+1} = w_k - a_k\, \tilde g(w_k, \eta_k)}$$

> **关键**：**不需要 $g$ 或 $\nabla g$ 的显式表达**，只需对每个 $w_k$ 能拿到一个带噪的输出 $\tilde g(w_k, \eta_k)$。这是**黑箱**方法。

### 直观示例

取 $g(w) = \tanh(w-1)$，$w^* = 1$（$\tanh 0 = 0$），$\eta = 0$（无噪），$a_k = 1/k$，$w_1 = 3$：

| $k$ | $w_k$ | $g(w_k)$ | $w_{k+1} = w_k - a_k g(w_k)$ |
| --- | --- | --- | --- |
| 1 | 3 | $\tanh 2 \approx 0.964$ | $3 - 1\cdot 0.964 = 2.036$ |
| 2 | 2.036 | $\tanh 1.036 \approx 0.776$ | $2.036 - 0.5\cdot 0.776 = 1.648$ |
| 3 | 1.648 | $\tanh 0.648 \approx 0.571$ | $1.648 - (1/3)\cdot 0.571 = 1.458$ |
| ... | ... | ... | $\to 1 = w^*$ |

**机制**：
- $w_k > w^* \Rightarrow g(w_k) > 0 \Rightarrow w_{k+1} < w_k$（向下走）
- $w_k < w^* \Rightarrow g(w_k) < 0 \Rightarrow w_{k+1} > w_k$（向上走）
- 步长 $a_k$ 逐渐减小，振荡幅度收敛

### 6.2.1 RM 收敛性

> **Theorem 6.1 (Robbins-Monro)**：RM 算法 **a.s. 收敛**到 $w^*$，若：
> 1. **$g$ 单调**：$0 < c_1 \le \nabla_w g(w) \le c_2$（$g$ 单增且导数有界）
> 2. **步长**：$\sum_k a_k = \infty$ 且 $\sum_k a_k^2 < \infty$
> 3. **噪声**：$\mathbb E[\eta_k|\mathcal H_k]=0$，$\mathbb E[\eta_k^2|\mathcal H_k]<\infty$（零均值有限方差，**不要求 Gaussian**）

### 三条件的含义

**条件 (a)（$g$ 单调）**：
保证根**存在且唯一**。若 $g$ 单调递减取 $-g$。若 $g = \nabla J$ 则等价于 $J$ **凸**——这就把 RM 与凸优化建立联系。

**条件 (b)（Robbins-Monro 条件）**：

$\sum a_k^2 < \infty \Rightarrow a_k \to 0$
保证 $w_{k+1} - w_k = -a_k \tilde g \to 0$，否则 $w_k$ 永远抖动不能收敛。

$\sum a_k = \infty$
$a_k$ 不能太快归零。证明：从初值 $w_1$ 出发，
$$|w_1 - w_\infty| = \Bigl|\sum_{k=1}^\infty a_k \tilde g(w_k,\eta_k)\Bigr| \le \sup_k|\tilde g|\cdot \sum a_k$$
若 $\sum a_k = b < \infty$ 且 $|w_1 - w^*| > b\cdot \sup|\tilde g|$，则 $w_k$ 永远到不了 $w^*$。

**满足该条件的典型序列**：$a_k = 1/k$
- $\sum_{k=1}^n 1/k \approx \ln n + \kappa$（调和数列，Euler 常数 $\kappa \approx 0.577$）→ 发散 ✓
- $\sum_{k=1}^\infty 1/k^2 = \pi^2/6 < \infty$（Basel 问题）✓

**实践中**：常取**足够小的常数** $\alpha_k \equiv \alpha$——虽不严格满足条件，但仍可在某种意义下收敛。在 non-stationary 环境（分布漂移）下，**常数步长**反而更可取——能持续跟踪变化。

**条件 (c)（噪声温和）**：
$\{\eta_k\}$ iid 零均值有限方差是充分条件，但 RM 只要求 $\eta_k$ 条件均值为零、条件二阶矩有限——更弱。

### 6.2.2 应用：均值估计

把 $g(w) = w - \mathbb E[X]$ 代入 RM：
- 根 $w^* = \mathbb E[X]$
- $\tilde g(w_k, \eta_k) = w_k - x_k$，噪声 $\eta_k = \mathbb E[X] - x_k$（满足 $\mathbb E[\eta_k]=0$）
- RM 迭代：$w_{k+1} = w_k - \alpha_k (w_k - x_k)$ —— **恰好回到 (6.4)！**

由 RM 定理：若 $\sum \alpha_k = \infty, \sum \alpha_k^2 < \infty$，$\{x_k\}$ iid 方差有限，则 $w_k \to \mathbb E[X]$ a.s. ——**无须知道 $X$ 的分布**。

## 6.3 Dvoretzky 定理（深入收敛分析）

RM 是 Dvoretzky 定理的特例。Dvoretzky 更通用，可证 RM 与 Q-learning 等。

> **Theorem 6.2 (Dvoretzky)**：对随机过程
> $$\Delta_{k+1} = (1-\alpha_k)\Delta_k + \beta_k \eta_k$$
> 若
> - $\sum \alpha_k = \infty,\ \sum \alpha_k^2 < \infty,\ \sum \beta_k^2 < \infty$
> - $\mathbb E[\eta_k|\mathcal H_k]=0$，$\mathbb E[\eta_k^2|\mathcal H_k] \le C$
>
> 则 $\Delta_k \to 0$ a.s.

证明思路：用 **quasimartingale（拟鞅）**收敛定理。Dvoretzky 比 RM 更一般——$\alpha_k, \beta_k$ 可以是**依赖历史的随机变量**。

### 用 Dvoretzky 证 RM

把 RM 化成 Dvoretzky 形式：$\Delta_k = w_k - w^*$，
$$w_{k+1} - w^* = w_k - w^* - a_k[g(w_k) - g(w^*) + \eta_k]$$
由中值定理 $g(w_k) - g(w^*) = \nabla g(w'_k)(w_k - w^*)$（$w'_k \in [w_k, w^*]$）：
$$\Delta_{k+1} = [1 - a_k \nabla g(w'_k)]\Delta_k + a_k(-\eta_k)$$

对应 Dvoretzky 的 $\alpha_k = a_k \nabla g(w'_k)$，$\beta_k = a_k$。由 $c_1 \le \nabla g \le c_2$：
- $\sum \alpha_k = \infty$ ✓
- $\sum \alpha_k^2 < \infty$ ✓
- $\sum \beta_k^2 = \sum a_k^2 < \infty$ ✓
- 噪声条件 ✓

→ Dvoretzky 适用 → $\Delta_k \to 0$。这凸显 Dvoretzky 的"$\alpha_k$ 可随机"威力——RM 中 $\alpha_k$ 实际依赖 $w_k$。

### 6.3.4 多变量推广 (Theorem 6.3)

> **Theorem 6.3**：对有限集合 $\mathcal S$ 上每个 $s$ 都有
> $$\Delta_{k+1}(s) = (1-\alpha_k(s))\Delta_k(s) + \beta_k(s)\eta_k(s)$$
> 要求：
> (a) $\sum_k \alpha_k(s) = \infty$、$\sum_k \alpha_k^2(s) < \infty$、$\sum_k \beta_k^2(s) < \infty$、$\mathbb E[\beta_k(s)|\mathcal H_k] \le \mathbb E[\alpha_k(s)|\mathcal H_k]$
> (b) $\|\mathbb E[\eta_k(s)|\mathcal H_k]\|_\infty \le \gamma \|\Delta_k\|_\infty$（**压缩性**）
> (c) $\text{var}[\eta_k(s)|\mathcal H_k] \le C(1 + \|\Delta_k(s)\|_\infty)^2$
>
> 则 $\Delta_k(s) \to 0$ a.s. 对每个 $s$。

> 💡 **重要意义**：本定理是证明 **Q-learning, SARSA 等 RL 算法收敛**的标准工具。压缩性 (b) 正对应 Bellman 算子的 $\gamma$-压缩。

## 6.4 随机梯度下降 (SGD)

### 问题
$$\min_w J(w) = \mathbb E[f(w, X)]$$
$X$ 的分布未知，$f$ 是关于 $w$ 的标量函数。

### 三种算法对比

| 方法 | 迭代公式 | 需要 |
| --- | --- | --- |
| **GD** | $w_{k+1} = w_k - \alpha_k \mathbb E[\nabla_w f(w_k, X)]$ | 知期望 |
| **BGD** ($n$ 全样本) | $w_{k+1} = w_k - \frac{\alpha_k}{n}\sum_{i=1}^n \nabla_w f(w_k, x_i)$ | $n$ iid 样本 |
| **MBGD** ($m \ll n$) | $w_{k+1} = w_k - \frac{\alpha_k}{m}\sum_{j\in I_k} \nabla_w f(w_k, x_j)$ | $m$ iid 样本/批 |
| **SGD** ($1$ 样本) | $\boxed{w_{k+1} = w_k - \alpha_k \nabla_w f(w_k, x_k)}$ | 1 iid 样本/步 |

### SGD 收敛的直觉

$$\nabla_w f(w_k, x_k) = \mathbb E[\nabla_w f(w_k, X)] + \underbrace{(\nabla_w f(w_k, x_k) - \mathbb E[\nabla_w f(w_k, X)])}_{\eta_k}$$

由 $x_k$ iid 且与 $w_k$ 独立可得 $\mathbb E[\eta_k] = 0$。所以
$$w_{k+1} = w_k - \alpha_k \mathbb E[\nabla_w f(w_k, X)] - \alpha_k \eta_k$$

——**SGD = GD + 零均值扰动**。零均值扰动不会破坏收敛（严格证明用 RM）。

### 6.4.1 应用：均值估计是 SGD 的特例

取 $f(w, X) = \frac{1}{2}\|w - X\|^2$，则
- $\nabla_w f(w, X) = w - X$
- $\mathbb E[\nabla_w f] = w - \mathbb E[X]$，置零得 $w^* = \mathbb E[X]$

SGD：
$$w_{k+1} = w_k - \alpha_k(w_k - x_k)$$

**——所以均值估计是 SGD 的特例**。

> 综合：**均值估计 ⊆ SGD ⊆ RM ⊆ Stochastic Approximation**。

### 6.4.2 SGD 收敛模式（关键直觉）

**相对误差**：
$$\delta_k \triangleq \frac{|\nabla_w f(w_k, x_k) - \mathbb E[\nabla_w f(w_k, X)]|}{|\mathbb E[\nabla_w f(w_k, X)]|}$$

由 $\mathbb E[\nabla_w f(w^*, X)] = 0$，用中值定理：
$$\mathbb E[\nabla_w f(w_k, X)] - \mathbb E[\nabla_w f(w^*, X)] = \mathbb E[\nabla^2 f(\tilde w_k, X)](w_k - w^*)$$

设 $f$ 严格凸 $\nabla^2 f \ge c > 0$：
$$|\mathbb E[\nabla_w f(w_k, X)]| \ge c|w_k - w^*|$$

所以
$$\boxed{\delta_k \le \frac{|\nabla_w f(w_k, x_k) - \mathbb E[\nabla_w f(w_k, X)]|}{c\cdot |w_k - w^*|}}$$

> **关键观察**：$\delta_k \propto 1/|w_k - w^*|$
> - $w_k$ **离 $w^*$ 远** → $\delta_k$ **小** → SGD 行为接近 GD → **快速收敛**
> - $w_k$ **接近 $w^*$** → $\delta_k$ **大** → 收敛呈现 **随机性**（小范围抖动）

**直观例**（均值估计 $w^* = \mathbb E[X]$）：
$$\delta_k = \frac{|(w_k - x_k) - (w_k - \mathbb E[X])|}{|w_k - \mathbb E[X]|} = \frac{|\mathbb E[X] - x_k|}{|w_k - w^*|}$$
随距离反比例。

### 6.4.3 确定性 SGD（无随机变量）

对 $\min_w J(w) = \frac{1}{n}\sum_{i=1}^n f(w, x_i)$，$\{x_i\}$ 是**确定数集**。
把 $X$ 视作均匀分布在 $\{x_i\}$ 上的随机变量：
$$J(w) = \frac{1}{n}\sum f(w, x_i) = \mathbb E[f(w, X)]$$

**结论**：从 $\{x_i\}$ 中**均匀独立采样**（可重复）→ 仍是 SGD，仍收敛。这就是深度学习中常说的 SGD 在每个 epoch 内 shuffle 样本的理论基础。

### 6.4.4 BGD vs MBGD vs SGD

均值估计示例（$\alpha_k = 1/k$）：
- **BGD**：每步用全部 $n$ 样本 → 直接得 $\bar x = w^*$（一步精确）
- **MBGD**：每步用 $m$ 个 → 子样本均值的均值
- **SGD**：每步用 1 个 → $\{x_j\}_{j=1}^k$ 的累计均值

**速度排序**：BGD > MBGD ($m$ 大) > MBGD ($m$ 小) > SGD。
**但**：SGD 在 $w_k$ 距 $w^*$ 远时收敛非常快（见 §6.4.2），且**每步代价小** → 总体效率常高于 BGD/MBGD。

**类比 PI 谱系**：BGD ↔ PI（多步精确）、MBGD ↔ Truncated PI、SGD ↔ VI（每步最少计算）。

### 6.4.5 SGD 收敛证明

> **Theorem 6.4 (SGD 收敛)**：若 $0 < c_1 \le \nabla^2 f \le c_2$、$\sum \alpha_k = \infty, \sum \alpha_k^2 < \infty$、$\{x_k\}$ iid，则 $w_k \to w^*$ a.s.

**证明**：构造 $g(w) = \mathbb E[\nabla_w f(w, X)]$，则 $g(w^*) = 0$。
$\tilde g(w_k, \eta_k) = \nabla_w f(w_k, x_k) = g(w_k) + \eta_k$。
验证三条件：
- $\nabla g = \mathbb E[\nabla^2 f] \in [c_1, c_2]$ ✓
- $\sum \alpha_k$ 条件 ✓
- $\mathbb E[\eta_k|\mathcal H_k] = 0$，由 $x_k$ iid；二阶矩有限 ✓

→ RM 定理适用 → $w_k \to w^*$。**SGD 是 RM 的特例。** $\square$

## 6.5 算法层级图

```
                   Stochastic Approximation
                            ↑
                            | (special case)
                            ↑
                          RM (6.5)
                            ↑
                            | (special case)
                            ↑
                          SGD (6.13)
                            ↑
                            | (special case)
                            ↑
                  Mean Estimation (6.4)
```

下章 TD 学习算法都是 SA 算法的具体应用——可视为针对 Bellman 方程的"均值估计"。

## 6.6 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| 什么是随机近似 (SA)？ | 解 root-finding/optimization 的随机迭代算法（带噪观测） |
| 为什么学随机近似？ | TD 算法本质是 SA 算法；为下一章铺路 |
| 为什么常讨论均值估计？ | $v_\pi, q_\pi$ 是均值；TD 形似均值估计 |
| RM 相比 GD 的优势？ | 不需要 $g$ 或 $\nabla g$ 的表达式（黑箱） |
| RM 的步长条件为何 $\sum a_k = \infty$ 且 $\sum a_k^2 < \infty$？ | 前者保证能到任意远的根；后者保证最终归零不振荡 |
| 实践中常用常数步长？为什么仍 work？ | 常数 $\alpha$ 收敛到 $w^*$ 附近抖动；non-stationary 环境下更可取 |
| SGD 的核心思想？ | 用单样本随机梯度替代真实期望梯度 |
| SGD 收敛快吗？ | 离最优远时快（≈GD），近时呈现随机性 |
| MBGD 优势？ | 比 SGD 方差小，比 BGD 灵活——折中 |
| SA、RM、SGD、均值估计关系？ | 包含关系（图见 §6.5）；后者都是前者的特例 |
| Dvoretzky 比 RM 强在哪？ | $\alpha_k$ 可以是随机的（依赖历史） |
| Theorem 6.3 的用途？ | 证明 Q-learning 等多变量 RL 算法收敛 |

## 🧠 公式速查

| 算法 | 公式 |
| --- | --- |
| 增量均值 | $w_{k+1} = w_k - \frac{1}{k}(w_k - x_k)$ |
| 一般均值估计 | $w_{k+1} = w_k - \alpha_k(w_k - x_k)$ |
| RM | $w_{k+1} = w_k - a_k \tilde g(w_k, \eta_k)$ |
| SGD | $w_{k+1} = w_k - \alpha_k \nabla_w f(w_k, x_k)$ |
| BGD | $w_{k+1} = w_k - \frac{\alpha_k}{n}\sum_i \nabla_w f(w_k, x_i)$ |
| MBGD | $w_{k+1} = w_k - \frac{\alpha_k}{m}\sum_{j\in I_k} \nabla_w f(w_k, x_j)$ |
| RM 步长条件 | $\sum a_k = \infty,\ \sum a_k^2 < \infty$ |
| Dvoretzky | $\Delta_{k+1} = (1-\alpha_k)\Delta_k + \beta_k \eta_k \to 0$ a.s. |
| SGD 相对误差 | $\delta_k \propto 1/|w_k - w^*|$（严格凸时） |

## 🔗 相关
- 上一章：[[Chapter 5 - Monte Carlo Methods]]
- 下一章：[[Chapter 7 - Temporal-Difference Methods]]
- 返回：[[Home]]
