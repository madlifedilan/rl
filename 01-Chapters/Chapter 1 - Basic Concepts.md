---
title: 第 1 章 · 基本概念 Basic Concepts
chapter: 1
tags: [chapter, mdp, basics, grid-world]
---

# 第 1 章 · 基本概念 Basic Concepts

> 通过 grid world 示例引入强化学习的基本要素，并最终以 **马尔可夫决策过程 (MDP)** 形式化所有概念。

## 1.0 全书地图：本章在哪里

书中 Figure 1.1 把全书组织成两条坐标轴：

- **横轴**：from *with model* → *without model*（是否依赖环境模型）
- **纵轴**：from *tabular representation* → *function representation*（值函数/策略的表示方式）

| 主线 | 章节 |
| --- | --- |
| 基础工具 | 第 1 章 基本概念 · 第 2 章 Bellman 方程 · 第 3 章 Bellman 最优方程 · 第 6 章 随机近似 |
| 有模型算法 | 第 4 章 值迭代 / 策略迭代 |
| 无模型 + 表格 | 第 5 章 Monte Carlo · 第 7 章 TD |
| 无模型 + 函数 | 第 8 章 价值函数法 · 第 9 章 策略梯度 · 第 10 章 Actor-Critic |

第 1 章的目标：先**用 grid world 直观地引入**所有概念，最后**用 MDP 框架统一形式化**。

## 1.1 Grid World 示例

考虑一个 3×3 网格世界：机器人（**agent**）在格子中移动，每个时刻只占据一个格子。
- 白色格子可进入；橙色（**forbidden**）格子是禁区
- 存在一个目标格 (**target**)
- 边界：撞墙不会出去，会被反弹回原格

**目标**：从任意起点找到一个 **"好"** 的策略到达目标格。
"好"的标准是三条：① 不进入禁区，② 不走弯路（避免不必要的 detour），③ 不撞边界。

> 💡 **为什么需要 RL，而不是规划？**
> 如果 agent 已知地图（状态转移、奖励函数全部已知），就退化为**规划问题**——可以用搜索（Dijkstra / A\*）一次性算出最优路径。
> 如果 agent **事先不了解环境**，就必须通过 **trial and error** 与环境交互来学习。这正是 RL 的核心场景，本章为此打基础。

后续 grid world 例子贯穿全书，因为它直观，便于演示新概念和算法。

## 1.2 状态与动作 (State & Action)

### 状态 (State)
- **状态 $s$**：描述 agent 相对环境的状况（**status**）。
- Grid world 中状态即位置，索引为 $s_1, s_2, \dots, s_9$（行优先）。
- **状态空间**：所有状态的集合 $\mathcal S = \{s_1, \dots, s_9\}$

### 动作 (Action)
- Grid world 中每个状态有 5 个动作：
  - $a_1$：上（upward）
  - $a_2$：右（rightward）
  - $a_3$：下（downward）
  - $a_4$：左（leftward）
  - $a_5$：不动（stay still）
- **动作空间** $\mathcal A(s)$：每个状态可与状态相关。

> ❓ **不同状态能否有不同的动作集？**
> 可以。例如左上角 $s_1$ 若不允许"撞墙"的动作，可设 $\mathcal A(s_1) = \{a_2, a_3, a_5\}$（删除 $a_1, a_4$）。但本书为通用起见，对**所有 $s$ 都取 $\mathcal A(s) = \mathcal A = \{a_1, \dots, a_5\}$**——把"撞墙"作为可选动作但施以负奖励。

## 1.3 状态转移 (State Transition)

状态转移：执行动作后，agent 从一个状态到另一个状态的过程。
**记法**：$s_1 \xrightarrow{a_2} s_2$。

### 两个关键边界情形

1. **越界（撞墙）**：在 $s_1$ 执行 $a_1$（向上），由于已在第一行，agent 被反弹：
   $$s_1 \xrightarrow{a_1} s_1$$
2. **进入禁区**：在 $s_5$ 执行 $a_2$（向右）进入禁区 $s_6$。书中讨论两种物理设定：
   - **Case 1**（本书采用）：禁区**可进入但受罚**——$s_5 \xrightarrow{a_2} s_6$，并获得 $r = r_{\text{forbidden}} = -1$
   - **Case 2**：禁区被墙包围、**不可进入**——$s_5 \xrightarrow{a_2} s_5$，agent 被反弹
   - **为什么选 Case 1？** 更一般、更有挑战性；学到的策略也对真实物理环境更鲁棒。

### 表格表示 (Table 1.1)

确定性转移可用表格描述——行是状态，列是动作，每格是下一个状态：

| | $a_1$↑ | $a_2$→ | $a_3$↓ | $a_4$← | $a_5$• |
|---|---|---|---|---|---|
| $s_1$ | $s_1$ | $s_2$ | $s_4$ | $s_1$ | $s_1$ |
| $s_2$ | $s_2$ | $s_3$ | $s_5$ | $s_1$ | $s_2$ |
| $s_3$ | $s_3$ | $s_3$ | $s_6$ | $s_2$ | $s_3$ |
| $s_4$ | $s_1$ | $s_5$ | $s_7$ | $s_4$ | $s_4$ |
| $s_5$ | $s_2$ | $s_6$ | $s_8$ | $s_4$ | $s_5$ |
| $s_6$ | $s_3$ | $s_6$ | $s_9$ | $s_5$ | $s_6$ |
| $s_7$ | $s_4$ | $s_8$ | $s_7$ | $s_7$ | $s_7$ |
| $s_8$ | $s_5$ | $s_9$ | $s_8$ | $s_7$ | $s_8$ |
| $s_9$ | $s_6$ | $s_9$ | $s_9$ | $s_8$ | $s_9$ |

### 概率表示 (一般情形)

表格**只能描述确定性转移**。一般用条件概率描述：
$$p(s'|s,a),\quad \sum_{s' \in \mathcal S} p(s'|s,a) = 1\ \text{for any}\ (s,a)$$

例如在 $s_1$ 执行 $a_2$（确定性场景）：

$$p(s_2|s_1,a_2)=1,\quad p(s_i|s_1,a_2)=0\ \ \forall i \ne 2.$$

**随机情形示例**：若有阵风，在 $s_1$ 执行 $a_2$ 可能被吹到 $s_5$，此时 $p(s_5|s_1,a_2)>0$。本书 grid world 用确定性转移以求简化。

## 1.4 策略 (Policy)

**策略 $\pi$**：告诉 agent 在每个状态选哪个动作。直观上可以用**箭头**画出。

### 确定性策略
$$\pi(a|s) =
\begin{cases} 1 & a = a^* \\ 0 & \text{otherwise} \end{cases}$$

例：$s_1$ 上向右的箭头对应
$$\pi(a_2|s_1)=1,\quad \pi(a_i|s_1)=0\ \forall i\ne 2.$$

### 随机策略
$$\pi(a_2|s_1)=0.5,\ \pi(a_3|s_1)=0.5,\ \text{其余为 0}$$
表示 $s_1$ 处 agent 以等概率向右或向下走。

### 表格表示 (Table 1.2)

行为状态，列为动作，每格是该 $(s,a)$ 的概率：

| | $a_1$↑ | $a_2$→ | $a_3$↓ | $a_4$← | $a_5$• |
|---|---|---|---|---|---|
| $s_1$ | 0 | 0.5 | 0.5 | 0 | 0 |
| $s_2$ | 0 | 0 | 1 | 0 | 0 |
| $s_3$ | 0 | 0 | 0 | 1 | 0 |
| $s_4$ | 0 | 1 | 0 | 0 | 0 |
| $s_5$ | 0 | 0 | 1 | 0 | 0 |
| $s_6$ | 0 | 0 | 1 | 0 | 0 |
| $s_7$ | 0 | 1 | 0 | 0 | 0 |
| $s_8$ | 0 | 1 | 0 | 0 | 0 |
| $s_9$ | 0 | 0 | 0 | 0 | 1 |

> 注意：第 8 章会引入用**参数化函数 $\pi(a|s;\theta)$** 来表示策略，以应对大规模 / 连续状态空间。

约束：$\sum_{a \in \mathcal A(s)} \pi(a|s) = 1$，对所有 $s$ 成立。

## 1.5 奖励 (Reward)

奖励是 RL 最独特的概念之一——执行 $a$ 后从环境获得**标量反馈** $r(s,a)$。

### 直觉
- $r > 0$：鼓励 (**encourage**) 该动作
- $r < 0$：惩罚 (**discourage**) 该动作
- $r = 0$：中性

> ❓ **正奖励能否表示惩罚？** 可以。把所有奖励取负号——此时常叫做 **cost**。关键是**相对值**，不是绝对值。

### Grid World 中的奖励设计

| 情形 | 奖励 |
| --- | --- |
| 撞边界 (boundary) | $r_{\text{boundary}} = -1$ |
| 进入禁区 (forbidden) | $r_{\text{forbidden}} = -1$ |
| 到达目标 (target) | $r_{\text{target}} = +1$ |
| 其他 | $r_{\text{other}} = 0$ |

### 表格表示 (Table 1.3)

每格是该 $(s,a)$ 的奖励——只能描述确定性奖励：

| | $a_1$↑ | $a_2$→ | $a_3$↓ | $a_4$← | $a_5$• |
|---|---|---|---|---|---|
| $s_1$ | $r_b$ | 0 | 0 | $r_b$ | 0 |
| $s_2$ | $r_b$ | 0 | 0 | 0 | 0 |
| $s_3$ | $r_b$ | $r_b$ | $r_f$ | 0 | 0 |
| $s_4$ | 0 | 0 | $r_f$ | $r_b$ | 0 |
| $s_5$ | 0 | $r_f$ | 0 | 0 | 0 |
| $s_6$ | 0 | $r_b$ | $r_t$ | 0 | $r_f$ |
| $s_7$ | 0 | 0 | $r_b$ | $r_b$ | $r_f$ |
| $s_8$ | 0 | $r_t$ | $r_b$ | $r_f$ | 0 |
| $s_9$ | $r_f$ | $r_b$ | $r_b$ | 0 | $r_t$ |

（其中 $r_b = r_{\text{boundary}} = -1$, $r_f = r_{\text{forbidden}} = -1$, $r_t = r_{\text{target}} = +1$）

### 概率表示

一般用条件概率 $p(r|s,a)$，且 $\sum_{r \in \mathcal R(s,a)} p(r|s,a) = 1$。

确定性例子：在 $s_1$ 执行 $a_1$（向上撞墙），
$$p(r=-1|s_1,a_1)=1,\quad p(r\ne -1|s_1,a_1)=0.$$

随机例子：学生认真学习——会获得正奖励（如考试高分），但**具体数值不确定**。

### 关键观察：目标状态 $s_9$ 不必终止

到达 $s_9$ 后过程**不必停止**：
- 在 $s_9$ 执行 $a_5$（不动）：仍在 $s_9$，奖励为 $r_{\text{target}} = +1$
- 在 $s_9$ 执行 $a_2$（向右撞墙）：仍在 $s_9$，但奖励为 $r_{\text{boundary}} = -1$

这种"目标状态视为普通状态"的处理方式，对建立统一的数学框架很重要（见 §1.6 episode → continuing 转换）。

> 🚨 **常见误解**：不能简单选"立即奖励最大"的动作！必须考虑长期 return。
> 例如某动作立即奖励为 $-1$（撞了一下墙）但能让 agent 进入一条更短到达目标的路径，长期 return 反而更高。
> 详见下一节比较两个策略的 return。

奖励是 **human-machine 接口**——人通过设计奖励来表达"期望 agent 做什么"。但奖励设计本身在复杂任务中并非易事，需要对问题足够理解。

## 1.6 轨迹、回报、回合 (Trajectory, Return, Episode)

### 轨迹 (Trajectory)
状态-动作-奖励链：
$$ s_1 \xrightarrow[r=0]{a_2} s_2 \xrightarrow[r=0]{a_3} s_5 \xrightarrow[r=0]{a_3} s_8 \xrightarrow[r=+1]{a_2} s_9 $$

### 回报 (Return) = 沿轨迹所有 $r$ 之和

**例 1（书中 Figure 1.6a，好策略）**：上述轨迹
$$\text{return} = 0 + 0 + 0 + 1 = 1$$

**例 2（书中 Figure 1.6b，差策略，经过禁区）**：
$$s_1 \xrightarrow[r=0]{a_3} s_4 \xrightarrow[r=-1]{a_3} s_7 \xrightarrow[r=0]{a_2} s_8 \xrightarrow[r=+1]{a_2} s_9$$
$$\text{return} = 0 - 1 + 0 + 1 = 0$$

→ **第一个策略 return 更大，所以更好**。这与直觉（避开禁区）一致。
**Return 可以用来评估策略好坏**——这是后续章节定义状态值的起点。

### 立即奖励 vs 未来奖励
**Return = immediate reward + future rewards**。立即奖励为负、未来奖励为正的情况存在——所以**不要短视**，应按总回报决策。

### 折扣回报 (Discounted Return)

**问题**：若把 $s_9$ 当作普通状态，轨迹可以无限长：
$$s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_3} s_5 \xrightarrow{a_3} s_8 \xrightarrow{a_2} s_9 \xrightarrow{a_5} s_9 \xrightarrow{a_5} s_9 \cdots$$
$$\text{return} = 0+0+0+1+1+1+\cdots = \infty\ \text{(发散！)}$$

**解决**：引入折扣率 $\gamma \in (0,1)$：
$$\boxed{G = \sum_{k=0}^\infty \gamma^k r_{k+1}}$$

**显式计算（上例）**：
$$\text{discounted return} = 0 + \gamma\cdot 0 + \gamma^2\cdot 0 + \gamma^3\cdot 1 + \gamma^4\cdot 1 + \cdots$$
$$= \gamma^3(1+\gamma+\gamma^2+\cdots) = \frac{\gamma^3}{1-\gamma}$$
（使用几何级数公式 $\sum_{k=0}^\infty \gamma^k = \frac{1}{1-\gamma}$。）

**折扣率的三个作用**：
1. 让无限轨迹的总和**有限**（避免发散）
2. 不再需要明确的"终止"条件，episodic / continuing 统一处理
3. **调节近期 vs 远期权重**：
   - $\gamma \to 0$：**近视**，只看眼前；策略短期最优
   - $\gamma \to 1$：**远视**，敢冒短期负奖励的风险博取长远利益

具体演示见第 3.5 节。

### 回合 / 试验 (Episode / Trial)
跟随策略与环境交互，可能在某些**终止状态**停止——所得（有限）轨迹称为 **episode**（也叫 trial）。
- 若策略和环境是随机的，**同一起点可生成不同 episode**
- 若全是确定的，**同一起点 episode 完全相同**

#### Episodic vs Continuing
- **Episodic task**：有终止状态，每个 episode 有限
- **Continuing task**：无终止，无限长

#### Episodic → Continuing 的两种统一方式

**方式 A：吸收态 (absorbing state)**
设计终止状态后续转移使 agent **永远停留**：
- 限制动作：$\mathcal A(s_9) = \{a_5\}$（只能不动）
- 或修改转移：$p(s_9|s_9, a_i) = 1$ 对所有 $a_i$
之后所有奖励为常值（通常设为 0）或继续累计 $r_{\text{target}}$。

**方式 B（本书采用）：当作普通状态**
不区分终止状态——agent 可以离开 $s_9$ 又回来。每次进入 $s_9$ 都获得 $r_{\text{target}}$。
- 学到的策略会自然"留在 $s_9$"以最大化 return
- 但**必须**用 $\gamma \in (0,1)$ 否则发散

## 1.7 马尔可夫决策过程 (MDP)

MDP 是描述**随机动态系统**的一般框架。把前面所有概念形式化：

### 关键组件

**1. 集合 (Sets)**
- 状态空间 $\mathcal S$
- 动作空间 $\mathcal A(s)$（与 $s$ 相关）
- 奖励集 $\mathcal R(s,a)$

**2. 模型 / 动态 (Model / Dynamics)**
- 状态转移概率 $p(s'|s,a)$，$\sum_{s'} p(s'|s,a) = 1$
- 奖励概率 $p(r|s,a)$，$\sum_{r \in \mathcal R(s,a)} p(r|s,a) = 1$

**3. 策略 (Policy)**
- $\pi(a|s)$，$\sum_a \pi(a|s) = 1$

**4. 马尔可夫性 (Markov property)**
"无记忆"性——下一状态 / 奖励只取决于当前状态-动作：
$$ p(s_{t+1}|s_t,a_t,\dots,s_0,a_0) = p(s_{t+1}|s_t,a_t) $$
$$ p(r_{t+1}|s_t,a_t,\dots,s_0,a_0) = p(r_{t+1}|s_t,a_t) $$

> Markov 性是后续推导 **Bellman 方程**的关键——递推关系才能成立。

### 模型的平稳性 (Stationary vs Nonstationary)

模型 $p(s'|s,a), p(r|s,a)$ 可以是：
- **Stationary**（time-invariant）：不随时间变化
- **Nonstationary**（time-variant）：随时间变化。例如 grid world 中"禁区会随时间出现/消失"

**本书只考虑 stationary 模型**。

### MDP 与 Markov Process / Markov Chain 的关系

- **固定策略 $\pi$**：MDP 退化为 **Markov Process (MP)** —— $\pi$ 把 $\pi(a|s)$ 和 $p(s'|s,a)$ "卷"成一个 $p_\pi(s'|s)$
- **Markov Chain**：离散时间 + 状态有限/可数的 MP。在本书中 MP 与 MC 互换使用。
- 本书主要考虑 **有限 MDP**（finite MDP）：状态数、动作数都有限——是最简单、应先完全理解的情形。

### Agent-环境闭环
- **Agent**：决策者，能 sense 状态、维护 $\pi$、execute action
- **Environment**：agent 之外的一切
- 闭环：state → policy → action → executor → 新 state + reward → interpreter → 反馈给 agent

## 1.8 轨迹生成的伪代码

虽然第 1 章没有显式算法，但根据 §1.6 的概念可以写出从 MDP + 策略生成轨迹的过程：

```
Input: MDP (S, A, p(s'|s,a), p(r|s,a)), policy π, start state s_0,
       horizon T (or terminal condition)

Initialize: trajectory ← [s_0]
For t = 0, 1, 2, ..., T-1:
    1. Sample action: a_t ~ π(·|s_t)
    2. Sample reward: r_{t+1} ~ p(·|s_t, a_t)
    3. Sample next state: s_{t+1} ~ p(·|s_t, a_t)
    4. Append (a_t, r_{t+1}, s_{t+1}) to trajectory
    5. If s_{t+1} is terminal: break

Compute return:
    G = Σ_{k=0}^{T-1} γ^k · r_{k+1}

Return: trajectory, G
```

该伪代码同时刻画了**确定性**（每步采样退化为查表）与**随机**（采样自分布）两种情形。

## 1.9 Q&A 精要

**1. 所有奖励都设为负或都为正可以吗？**
可以。决定行为的是奖励的**相对值**，不是绝对值。对奖励做**仿射变换**（加常数、乘正常数）不改变最优策略。
- 例：$r_b=-1, r_f=-1, r_t=+1, r_o=0$ 全减 $2$：$r_b=-3, r_f=-3, r_t=-1, r_o=-2$，最优策略不变（第 3.5 节会证明）。

**2. 奖励是下一状态的函数吗？**
形式上 $r$ 是 $(s,a)$ 的函数。即使奖励"看起来"由 $s'$ 决定，由于 $s'$ 也由 $(s,a)$ 决定，可等价写为
$$p(r|s,a) = \sum_{s'} p(r|s,a,s')\,p(s'|s,a)$$
这种写法便于建立 Bellman 方程（第 2 章）。

**3. 不同状态能否有不同的动作集？**
可以。如角格 $s_1$ 删除会撞墙的 $\{a_1, a_4\}$。但本书选择**通用**写法：所有 $s$ 共用 $\mathcal A$，把撞墙转化为负奖励。

**4. 表格 vs 函数表示？**
表格表示直观、便于教学，但**只能描述确定性**且不适合大规模 / 连续状态空间。第 8 章会引入**函数表示**（如神经网络）作为通用工具。

## 🧠 核心公式速查

| 概念 | 公式 |
| --- | --- |
| 回报 | $G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}$ |
| 几何求和 (折扣) | $\sum_{k=0}^\infty \gamma^k = \frac{1}{1-\gamma}$ |
| 状态转移 | $p(s'\|s,a)$，$\sum_{s'} p(s'\|s,a)=1$ |
| 奖励 | $p(r\|s,a)$，$\sum_r p(r\|s,a)=1$ |
| 策略 | $\pi(a\|s)$，$\sum_a \pi(a\|s)=1$ |
| 马尔可夫性 | $p(s_{t+1}\|s_t,a_t,\text{history}) = p(s_{t+1}\|s_t,a_t)$ |
| 奖励重写 | $p(r\|s,a) = \sum_{s'} p(r\|s,a,s')p(s'\|s,a)$ |

## 🧭 速查：术语对照

| 中文 | 英文 | 记号 |
| --- | --- | --- |
| 状态 / 状态空间 | state / state space | $s$ / $\mathcal S$ |
| 动作 / 动作空间 | action / action space | $a$ / $\mathcal A(s)$ |
| 状态转移概率 | state transition probability | $p(s'\|s,a)$ |
| 奖励 / 奖励概率 | reward / reward probability | $r$ / $p(r\|s,a)$ |
| 策略 | policy | $\pi(a\|s)$ |
| 轨迹 / 回合 | trajectory / episode | — |
| 回报 / 折扣回报 | return / discounted return | $G$ |
| 折扣率 | discount rate | $\gamma$ |
| 马尔可夫决策过程 | Markov decision process | MDP |
| 马尔可夫过程 / 链 | Markov process / chain | MP / MC |
| 模型 / 动态 | model / dynamics | $p(s'\|s,a), p(r\|s,a)$ |
| 平稳模型 | stationary model | — |
| 吸收态 | absorbing state | — |
| 回合式 / 持续式任务 | episodic / continuing task | — |

## 🔗 相关
- 下一章：[[Chapter 2 - State Values and Bellman Equation]]
- 返回：[[Home]]
