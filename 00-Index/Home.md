---
title: 强化学习数学基础 · 知识库主页
tags: [moc, reinforcement-learning, home]
aliases: [Home, MOC, 主页]
---

# 强化学习数学基础 (Mathematical Foundation of Reinforcement Learning)

> 作者：赵世钰 (Shiyu Zhao) ｜西湖大学
> 本笔记库基于本书 PDF 整理，提供章节导航、要点速查与相关讲义对照。

## 📖 阅读路径

```mermaid
graph LR
  A[Ch1 基本概念] --> B[Ch2 Bellman 方程]
  B --> C[Ch3 最优 Bellman 方程]
  C --> D[Ch4 值迭代/策略迭代]
  D --> E[Ch5 蒙特卡洛]
  E --> F[Ch6 随机近似]
  F --> G[Ch7 时序差分]
  G --> H[Ch8 值函数方法]
  H --> I[Ch9 策略梯度]
  I --> J[Ch10 Actor-Critic]
```

## 🧭 前言与总览
- [[Preface|前言 Preface]]
- [[Overview|本书概览 Overview]]
- [[Table of Contents|目录 Table of Contents]]

## 📚 章节笔记

| #   | 标题                                                                    | 主题             |
| --- | --------------------------------------------------------------------- | -------------- |
| 1   | [[Chapter 1 - Basic Concepts\|基本概念]]                                   | MDP、状态、动作、奖励   |
| 2   | [[Chapter 2 - State Values and Bellman Equation\|状态值与贝尔曼方程]]           | 状态值、贝尔曼方程      |
| 3   | [[Chapter 3 - Optimal State Values and Bellman Optimality Equation\|最优状态值与贝尔曼最优方程]] | 最优策略、BOE      |
| 4   | [[Chapter 4 - Value Iteration and Policy Iteration\|值迭代与策略迭代]]         | 动态规划方法         |
| 5   | [[Chapter 5 - Monte Carlo Methods\|蒙特卡洛方法]]                            | 无模型估计          |
| 6   | [[Chapter 6 - Stochastic Approximation\|随机近似]]                         | RM 算法、SGD       |
| 7   | [[Chapter 7 - Temporal-Difference Methods\|时序差分方法]]                    | TD、Sarsa、Q-learning |
| 8   | [[Chapter 8 - Value Function Methods\|值函数方法]]                          | 函数近似、DQN       |
| 9   | [[Chapter 9 - Policy Gradient Methods\|策略梯度方法]]                        | REINFORCE      |
| 10  | [[Chapter 10 - Actor-Critic Methods\|Actor-Critic 方法]]                  | AC、A2C、DPG、TRPO/PPO |

## 📎 附录
- [[Appendix|附录 Appendix]]
- [[Errata|勘误 Errata]]

## 🔗 资源
- 原始书籍 PDF：[[Book-all-in-one.pdf|全书一体版]]
- 配套代码：`Book-Mathematical-Foundation-of-Reinforcement-Learning/Code for grid world`

## 🏷️ 标签
#reinforcement-learning #mdp #bellman-equation #dynamic-programming #monte-carlo #temporal-difference #policy-gradient #actor-critic
