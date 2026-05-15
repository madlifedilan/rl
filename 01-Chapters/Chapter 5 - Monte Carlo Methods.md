---
title: 第 5 章 · 蒙特卡洛方法 Monte Carlo Methods
chapter: 5
tags: [chapter, monte-carlo, model-free, exploring-starts, epsilon-greedy, exploration-exploitation]
---

# 第 5 章 · 蒙特卡洛方法

> **本章核心**：首次进入 **model-free** RL。哲学：
> **"没有模型就必须有数据；没有数据就必须有模型；两者都没有，则无法找到最优策略。"**
> 这里的"数据"在 RL 中指 **agent 与环境的交互经验 (episodes / trajectories)**。
>
> 本章三种算法：MC Basic → MC Exploring Starts → MC $\varepsilon$-Greedy，逐步增强**样本效率**与**实用性**。

## 5.0 本章在书中的位置
- 横轴坐标：from *with model* → **to without model**（本章是无模型的第一站）
- 纵轴坐标：仍是 *tabular representation*

## 5.1 动机：均值估计

为何关心均值估计？因为 $v_\pi(s) = \mathbb E[G_t|S_t=s]$ 和 $q_\pi(s,a) = \mathbb E[G_t|S_t=s, A_t=a]$ 都是 returns 的期望——**估计 $v_\pi, q_\pi$ 本质上就是均值估计**。

### 两种方法
| 方法 | 公式 | 需要 |
| --- | --- | --- |
| Model-based | $\mathbb E[X] = \sum_x p(x) x$ | 分布 $p(x)$ |
| Model-free（**MC**） | $\mathbb E[X] \approx \bar x = \frac{1}{n} \sum_{j=1}^n x_j$ | $n$ 个 iid 样本 |

### 抛硬币示例
$X = +1$（正面）或 $-1$（反面），$P(X=1)=P(X=-1)=0.5$。
- Model-based：$\mathbb E[X] = 0.5\cdot 1 + 0.5\cdot(-1) = 0$
- Model-free：抛 $n$ 次硬币记录 $x_1, \dots, x_n$，$\bar x \to 0$ 当 $n \to \infty$

### 大数定律 (Law of Large Numbers, Box 5.1)

设 $\{x_i\}_{i=1}^n$ **iid**，$\bar x = \frac{1}{n}\sum x_i$。

**无偏性**：$\mathbb E[\bar x] = \mathbb E[\frac{1}{n}\sum_i x_i] = \frac{1}{n}\sum_i \mathbb E[x_i] = \mathbb E[X]$。

**方差衰减**（用独立性）：
$$\text{Var}[\bar x] = \text{Var}[\tfrac{1}{n}\sum_i x_i] = \tfrac{1}{n^2}\sum_i \text{Var}[x_i] = \tfrac{1}{n^2}\cdot n\,\text{Var}[X] = \tfrac{1}{n}\text{Var}[X]$$

→ $n$ 越大，估计越精确。

> ⚠️ 必须 **iid**！若样本相关，估计可能完全失效。极端反例：所有样本恒等于第一个，则 $\bar x \equiv x_1$，无论多少样本都没用。

> 💡 **MC method 的广义含义**：任何用随机样本求估计 / 解问题的技术。RL 中我们用它估计 returns 的期望。

## 5.2 MC Basic：最简单的 MC 算法

### 5.2.1 从 PI 转为 model-free

回顾 PI 的两步：
1. **PE**：解 $\mathbf v_{\pi_k} = \mathbf r_{\pi_k} + \gamma P_{\pi_k} \mathbf v_{\pi_k}$
2. **Improvement**：$\pi_{k+1}(s) = \arg\max_\pi \sum_a \pi(a|s) q_{\pi_k}(s,a)$

**关键观察**：两步的**核心都是动作值 $q_{\pi_k}$**。计算 $q$ 有两途：

**Model-based**：先解 $v_{\pi_k}$，然后用模型转：
$$q_{\pi_k}(s,a) = \sum_r p(r|s,a)\, r + \gamma \sum_{s'} p(s'|s,a)\, v_{\pi_k}(s')$$

**Model-free**：由定义直接采样估计：
$$q_{\pi_k}(s,a) = \mathbb E[G_t \mid S_t=s, A_t=a] \approx \frac{1}{n}\sum_{i=1}^n g^{(i)}_{\pi_k}(s,a)$$
其中 $g^{(i)}$ 是从 $(s,a)$ 出发跟随 $\pi_k$ 得到的第 $i$ 条 episode 的折扣回报。

> 💡 **MC-RL 的核心思想**：把 PI 中 model-based 的 $q$ 计算替换为采样回报均值。

> 📌 注意 **直接估计 $q$，而不是先估 $v$**。否则还得用模型把 $v$ 转 $q$，等于没绕开模型。

### 5.2.2 算法

**伪代码（Algorithm 5.1, MC Basic）**：
```
Input: γ ∈ (0,1), initial guess π_0
Goal: search for an optimal policy

For k = 0, 1, 2, ... until convergence:
    # ===== Policy Evaluation (MC) =====
    For each s ∈ S:
        For each a ∈ A(s):
            从 (s, a) 出发，跟随 π_k 收集 n 条 episodes
            对每条 episode 计算回报 g^(i)(s,a)
            q_k(s,a) ← (1/n) Σ_i g^(i)(s,a)

    # ===== Policy Improvement (greedy) =====
    For each s ∈ S:
        a*_k(s) ← argmax_a q_k(s,a)
        π_{k+1}(a|s) ← 1 if a = a*_k(s) else 0

Return: π^* ≈ π_{k+1}
```

**收敛性**：样本足够多时收敛（与 PI 一致）。实际中 episodes 数往往不足——类似 truncated PI，估计不精确通常也能 work。

### 5.2.3 完整示例：3×3 grid 第一次迭代

初始策略 $\pi_0$（书 Figure 5.3）：除 $s_1, s_3$ 外都已合理；$s_1$ 处选了次优动作。$\gamma=0.9$，$r_{\text{forbidden}}=r_{\text{boundary}}=-1$，$r_{\text{target}}=1$。

由于模型与策略都确定，每个 $(s,a)$ **一条 episode 就足够**估 $q$（无随机性）。
对 $s_1$ 的 5 个动作分别从 $(s_1, a_i)$ 起：

**$(s_1, a_1)$**：撞墙反弹。episode：$s_1 \xrightarrow{a_1} s_1 \xrightarrow{a_1} s_1 \cdots$
$$q_{\pi_0}(s_1, a_1) = -1 + \gamma(-1) + \gamma^2(-1) + \cdots = \frac{-1}{1-\gamma} = -10$$

**$(s_1, a_2)$**：进入禁区路径但最终到目标。episode：$s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_3} s_5 \xrightarrow{a_3} s_8 \xrightarrow{a_2} s_9 \cdots$
$$q_{\pi_0}(s_1, a_2) = 0 + \gamma\cdot 0 + \gamma^2\cdot 0 + \gamma^3\cdot 1 + \gamma^4\cdot 1 + \cdots = \frac{\gamma^3}{1-\gamma}$$

**$(s_1, a_3)$**：episode：$s_1 \xrightarrow{a_3} s_4 \xrightarrow{a_2} s_5 \xrightarrow{a_3} s_8 \xrightarrow{a_2} s_9 \cdots$，同样得
$$q_{\pi_0}(s_1, a_3) = \frac{\gamma^3}{1-\gamma}$$

**$(s_1, a_4)$**：撞左墙反弹。$q_{\pi_0}(s_1, a_4) = -1 + \gamma\cdot q_{\pi_0}(s_1, \text{policy})$，**取最大** $q$ 后即可比较。

依此类推。$\arg\max_a q$ 可能在 $a_2$ 或 $a_3$（同最大值，并列）→ Policy 改进选其一。

### 5.2.4 示例：episode 长度与稀疏奖励

5×5 grid world，$\gamma=0.9$。只用单条 episode（确定环境）估 $q$，观察 episode 长度的影响：
- **长度 = 1**：仅紧邻目标的格子有非零 $q$
- **长度 = 2, 3, 4**：值范围逐渐扩大
- **长度 = 15**（左下角到目标最小步数）：可达全图，但值精度差
- **长度 = 30**：策略已最优（虽然值未到 10）
- **长度 = 100**：完全收敛

#### 稀疏奖励问题 (Sparse Reward)

只有到达目标才有正奖励 → **要求 episode 足够长才能"碰到"正奖励**。状态空间大时极困难——agent 可能跑很久都没到目标，所有 $q$ 估计接近 0，无法学习。

**解法**：
1. **奖励重塑 (reward shaping)**：在目标附近设小正奖励形成"吸引势场"。但要小心——见 §3.5 的仿射不变性讨论
2. **更长 episodes / 重复实验**
3. **引入更多 exploration**（见 §5.3, §5.4）

## 5.3 MC Exploring Starts

### 5.3.1 更高效地使用样本：visit 策略

考察一条 episode：
$$s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_4} s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_3} s_5 \xrightarrow{a_1} \cdots$$

每次某个 $(s,a)$ 在 episode 中出现 → 一次 **visit**。三种 visit 策略：

| 策略 | 描述 | 样本效率 |
| --- | --- | --- |
| **Initial-visit** | 仅用整段 episode 估**首个** $(s_0, a_0)$ 的值 | 最低 (MC Basic 采用) |
| **First-visit** | 每个 $(s,a)$ 仅算**首次**出现后的回报（同一 episode 内） | 中 |
| **Every-visit** | 每次访问都从该点起累计回报作为一次样本 | 最高 |

> ⚠️ **Every-visit 的 caveat**：同一 episode 内多次 visit 的样本**不独立**（共享后续 trajectory）。若访问之间间隔大，相关性弱；间隔小则相关性强可能引入偏差。**First-visit 更安全**。

### 5.3.2 更高效地更新策略

- **MC Basic**：等**所有** $(s,a)$ 的 episodes 都跑完再更新策略
- **更高效**：每条 episode 一来就**就地**做一次 $q$ 估计 + 策略改进

这就是 **Generalized Policy Iteration (GPI)** 的具体体现——不必等到 $q$ 精确才更新策略。

### 5.3.3 MC Exploring Starts 算法

```
Input: γ ∈ (0,1), initial policy π
Initialize: Returns(s,a) ← 0, N(s,a) ← 0,  q(s,a) ← 0  for all (s,a)

For each episode:
    # === Exploring Starts：起点要遍布所有 (s,a) ===
    随机选起点 (s_0, a_0)，确保所有 (s,a) 都可能被选中

    # === 生成 episode ===
    Generate trajectory: s_0, a_0, r_1, s_1, a_1, r_2, ..., s_{T-1}, a_{T-1}, r_T
    (动作按当前 π 采样，状态按 model 转移)

    # === 反向遍历计算 g 并更新 ===
    g ← 0
    For t = T-1, T-2, ..., 0:
        g ← γ·g + r_{t+1}             # 反向折扣累加

        # First-visit check (可选)：跳过若 (s_t, a_t) 在前面已出现
        # if (s_t, a_t) appeared before in this episode: continue

        Returns(s_t, a_t) ← Returns(s_t, a_t) + g
        N(s_t, a_t) ← N(s_t, a_t) + 1
        q(s_t, a_t) ← Returns(s_t, a_t) / N(s_t, a_t)

        # Policy improvement (在线)
        a*(s_t) ← argmax_a q(s_t, a)
        π(a | s_t) ← 1 if a = a*(s_t) else 0
```

> 💡 **反向遍历**：从终态往前算 $g \leftarrow \gamma g + r_{t+1}$ 等价于折扣定义，但只需 **$O(T)$** 而非每位置重算。

### 5.3.4 Exploring Starts 条件

> **Exploring Starts (ES) 条件**：每个 $(s,a)$ 都有非零概率被作为 episode 起点，且**被无限多次访问** (in the limit)。

**为什么需要？**
若某动作从未被探索，其 $q$ 估计永远不准 → 贪心策略可能永远错过最优动作。
**ES 条件是理论上的必要假设**。

**实际问题**：很难满足——
- 物理环境中无法任意选起点
- 大状态空间下计算成本爆炸

> → 下一节用 soft 策略消除该假设。

## 5.4 MC $\varepsilon$-Greedy：无须 Exploring Starts

### 5.4.1 Soft 策略

**Soft 策略**：对任意 $(s,a)$ 都有 $\pi(a|s) > 0$。

**关键性质**：一条**足够长**的 episode 可访问到所有 $(s,a)$ —— 等价于"内置探索"，免去 ES。

### 5.4.2 $\varepsilon$-Greedy

$$\boxed{\pi(a|s) = \begin{cases} 1 - \frac{\varepsilon}{|\mathcal A(s)|}(|\mathcal A(s)|-1), & a = a^* \\ \frac{\varepsilon}{|\mathcal A(s)|}, & a \ne a^* \end{cases}}$$

简化：贪心动作 $a^*$ 的概率为 $1 - \varepsilon + \frac{\varepsilon}{|\mathcal A|}$，其它每个为 $\frac{\varepsilon}{|\mathcal A|}$。**概率和为 1**：
$$\Bigl(1-\varepsilon+\frac{\varepsilon}{|\mathcal A|}\Bigr) + (|\mathcal A|-1)\frac{\varepsilon}{|\mathcal A|} = 1$$

| $\varepsilon$ | 行为 |
| --- | --- |
| $\varepsilon=0$ | 纯贪心（与 PI 一致） |
| $\varepsilon=1$ | 均匀随机（最强探索） |
| 介于之间 | 混合 |

**贪心动作概率 $\ge$ 其它动作**：
$$1-\varepsilon+\frac{\varepsilon}{|\mathcal A|} \ge \frac{\varepsilon}{|\mathcal A|}\ \Leftrightarrow\ 1-\varepsilon \ge 0\ \checkmark$$

### 采样实现
```
sample x ~ Uniform[0, 1]
If x ≥ ε:   选 a*（贪心）
Else:       在 |A| 个动作中均匀随机选一个
```

### 5.4.3 算法
唯一改动：策略改进步骤从"硬贪心"换为 "$\varepsilon$-贪心"：

约束集 $\Pi_\varepsilon = \{\pi : \pi(a|s) \ge \varepsilon/|\mathcal A|\ \forall (s,a)\}$。
$$\pi_{k+1} = \arg\max_{\pi \in \Pi_\varepsilon} \sum_a \pi(a|s) q_{\pi_k}(s,a)$$

解：把"最大"概率给 $\arg\max_a q_{\pi_k}(s,a)$，其它均分 $\varepsilon/|\mathcal A|$ —— 正是 $\varepsilon$-greedy。

**优点**：起点不再要求 exploring starts；单条足够长的 episode 即可覆盖所有 $(s,a)$。

### 5.4.4 是否仍能找到最优策略？

> $\varepsilon$-greedy 策略集 $\Pi_\varepsilon$ 是 $\Pi$ 的**真子集**。
> 算法收敛到 **$\Pi_\varepsilon$ 内的最优**，不一定是全局最优。
> 当 $\varepsilon \to 0$ 时，两者一致。

### 5.4.5 示例
单条 1,000,000 步的 episode、$\varepsilon=0.5$、初始均匀策略：**两次迭代即收敛**。
关键：单 episode 已覆盖所有 $(s,a)$，每个动作值的均值估计充分。

## 5.5 探索-利用权衡 (Exploration vs Exploitation)

- **Exploration（探索）**：尝试更多动作 → 准确评估
- **Exploitation（利用）**：选当前最大 $q$ 的动作 → 累计奖励

> $\varepsilon$-greedy 本质：**以 exploitation/最优性 换取 exploration**。

### 5.5.1 $\varepsilon$ 对最优性的影响

> **$\varepsilon$ 增大 → $\varepsilon$-greedy 策略的状态值下降**。

**反直觉案例**：$\varepsilon = 0.5$ 时**目标状态 $s_9$ 的值最低**！
原因：在目标附近随机走 50% 概率会**误入禁区**（target 周围常有 forbidden 格）。此时"最优 $\varepsilon$-greedy 策略"竟是"从目标逃离"——非常反直觉。

> ⚠️ $\varepsilon$ 大时，最优 $\varepsilon$-greedy 策略与全局最优策略**不一致**。要让两者一致，$\varepsilon$ 必须**足够小**（如 0.1）。

### 5.5.2 $\varepsilon$ 对探索能力的影响
- $\varepsilon=1$：均匀，单 episode 各 $(s,a)$ 访问次数均匀
- $\varepsilon=0.5$：100 万步内某些 $(s,a)$ 访问 25 万次而另一些仅几十次（贪心动作仍占优势）
- $\varepsilon=0.1$：探索更不均匀

### 5.5.3 实用技巧：$\varepsilon$-decay

$$\varepsilon_k = \max(\varepsilon_{\min},\, \varepsilon_0 \cdot \rho^k)\quad \text{或}\quad \varepsilon_k = \varepsilon_0/(1+k)$$

- 开始大（强探索，避免局部最优）
- 逐步降小（强利用，收敛到全局最优）

许多 DQN / Q-learning 实现都用 $\varepsilon$-decay。

## 5.6 总结

| 算法 | 关键技巧 | ES 条件 | 备注 |
| --- | --- | --- | --- |
| MC Basic | 把 PI 的 PE 步换成 MC 估计 | 需要 | 教学用，效率最低 |
| MC Exploring Starts | First-visit/Every-visit + 反向回溯 + 在线改进 | 需要 | 效率高 |
| MC $\varepsilon$-Greedy | 用 $\varepsilon$-greedy 软化策略 | **不需要** | 实用首选 |

**关键认识**：三者**基本思想相同**（采样估 $q$ + 策略改进）；复杂度递增是为了**样本效率**和**实用性**。学习时务必把核心思想与工程优化区分开。

**与后续章节的连接**：
- MC 必须**完整 episode 结束后**才能算 return → episode-by-episode 更新
- 第 7 章 TD：能**每步**更新（incremental），适用于持续任务
- 第 6 章先讲随机近似（增量更新的数学基础）

## 5.7 Q&A 精要

| 问题 | 回答 |
| --- | --- |
| 什么是 MC 估计？ | 用随机样本逼近期望 |
| MC 与 RL 的关系？ | $v_\pi, q_\pi$ 是 returns 的期望，估计它们即均值估计问题 |
| MC-RL 的核心思想？ | 把 PI 转为 model-free——用采样回报替代模型计算 $q$ |
| 为什么直接估 $q$ 不估 $v$？ | 估 $v$ 后还要用模型转 $q$，没绕开模型 |
| Initial / First / Every-visit 区别？ | 同一 episode 内用几次起点估几个 $(s,a)$ 的策略；效率递增；every-visit 有相关性问题 |
| Exploring Starts 是什么？为什么需要？ | 每个 $(s,a)$ 都需做起点足够多次；否则某动作未被探索 |
| 怎么去掉 ES 条件？ | 用 soft 策略（如 $\varepsilon$-greedy） |
| $\varepsilon$-greedy 是最优吗？ | 是 $\Pi_\varepsilon$ 内最优；不一定全局最优 |
| 一条 episode 能覆盖所有 $(s,a)$ 吗？ | 可以，若策略 soft + episode 足够长 |
| 反向回溯 $g$ 的好处？ | $O(T)$ 计算全部 returns |
| $\varepsilon$ 太大有什么风险？ | 最优 $\varepsilon$-greedy 与全局最优偏差大；目标周围值反而低 |
| 为什么用 $\varepsilon$-decay？ | 早期探索充分、晚期收敛到最优 |

## 🧠 公式速查

| 概念 | 公式 |
| --- | --- |
| 大数定律（均值） | $\bar x = \frac{1}{n}\sum_i x_i \to \mathbb E[X],\ \text{Var}[\bar x] = \frac{1}{n}\text{Var}[X]$ |
| MC 动作值估计 | $q_{\pi_k}(s,a) \approx \frac{1}{n}\sum_i g_{\pi_k}^{(i)}(s,a)$ |
| $\varepsilon$-greedy | 贪心: $1-\varepsilon+\varepsilon/\|\mathcal A\|$；其它: $\varepsilon/\|\mathcal A\|$ |
| 反向回报回溯 | $g \leftarrow \gamma g + r_{t+1}$（从末尾向前） |
| 几何级数 | $\sum_{k=0}^\infty \gamma^k r = r/(1-\gamma)$ |

## 🔗 相关
- 上一章：[[Chapter 4 - Value Iteration and Policy Iteration]]
- 下一章：[[Chapter 6 - Stochastic Approximation]]
- 返回：[[Home]]
