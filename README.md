<div align="center">

<pre style="font-family: 'Courier New', monospace; font-size: 12px; line-height: 1.15; color: #111b2a;">
██╗  ██╗██████╗  ██████╗ ████████╗██╗ ██████╗███████╗
╚██╗██╔╝██╔══██╗██╔═══██╗╚══██╔══╝██║██╔════╝██╔════╝
 ╚███╔╝ ██████╔╝██║   ██║   ██║   ██║██║     ███████╗
 ██╔██╗ ██╔══██╗██║   ██║   ██║   ██║██║     ╚════██║
██╔╝ ██╗██████╔╝╚██████╔╝   ██║   ██║╚██████╗███████║
╚═╝  ╚═╝╚═════╝  ╚═════╝    ╚═╝   ╚═╝ ╚═════╝╚══════╝
</pre>

# Xbotics 具身智能教程（21 讲）

### 让机器人听懂指令，动手完成任务

真机优先 · 仿真兜底 · 失败可复盘 · 浏览器也能开练

<br/>

[![License: MIT](https://img.shields.io/badge/License-MIT-0052cc?style=for-the-badge&labelColor=111b2a)](LICENSE)
[![21 Lectures](https://img.shields.io/badge/讲次-21-ff6b6b?style=for-the-badge&labelColor=111b2a)](#course-map)
[![6 Labs](https://img.shields.io/badge/在线实验-6-4ecdc4?style=for-the-badge&labelColor=111b2a)](#online-labs)
[![6 Routes](https://img.shields.io/badge/学习路线-6-ffa94d?style=for-the-badge&labelColor=111b2a)](#learning-routes)
[![Community](https://img.shields.io/badge/社区-Xbotics-1a1a2e?style=for-the-badge&labelColor=fc5925)](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide)

<br/>

| 🚀 马上开始 | 📖 怎么学 | 🧪 先玩实验 | 🗺 选路线 | 🌐 英文 |
|:---:|:---:|:---:|:---:|:---:|
| [快速开始](#quick-start) | [**学习指南**](docs/learning-guide.md) | [在线实验室](#online-labs) | [六条路线](#learning-routes) | [README_EN](README_EN.md) |

</div>

---

## 这门课解决什么问题

大模型会「讲」怎么抓杯子，并不等于机器人能稳定抓住杯子。  
具身智能难在**整条系统链路**：感知 → 决策 → 执行 → 反馈 → 数据回流。缺一环，热闹就停在 PPT 上。

> **一句话定位**：围绕真实机器人任务，把闭环跑通、把失败写清楚。  
> Guide 帮你看全局，本教程带你动手跑完整闭环。

仓库：[Xbotics-Embodied-AI-Handbook](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Handbook) · 社区：[Embodied-Guide](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide)

```mermaid
flowchart LR
  A[观察] --> B[决策]
  B --> C[执行]
  C --> D[环境变化]
  D --> E[反馈]
  E --> A
  C --> F[失败复盘]
  F --> G[数据回流]
  G --> B
```

---

<span id="how-to-learn"></span>

## 怎么学：三步上手

详细版见 **[`docs/learning-guide.md`](docs/learning-guide.md)**（网站同步页：`/guide`）。

```mermaid
flowchart TD
  S[你是谁?] --> Z[零基础]
  S --> V[视觉/控制]
  S --> M[VLA/数据]
  S --> R[RL]
  S --> N[导航/Agent]
  Z --> P1[路线: 零基础体验<br/>L1→L3→L5→L7]
  V --> P2[路线: 视觉操作<br/>L1–L7]
  M --> P3[路线: 数据与 VLA<br/>L8–L13]
  R --> P4[路线: 强化学习<br/>L3→L5→L14–L16]
  N --> P5[路线: VLN / Agent<br/>L4→L17–L21]
  P1 --> W[每周闭环]
  P2 --> W
  P3 --> W
  P4 --> W
  P5 --> W
  W --> T[读导读 → 网站实验 → code Demo → 失败复盘 → 勾进度]
```

| 步骤 | 做什么 | 打开哪里 |
|------|--------|----------|
| ① 选背景 | 用上表锁定一条路线 | [学习指南](docs/learning-guide.md) · [路线表](#learning-routes) |
| ② 先动手 | 浏览器完成首个实验（无需 GPU） | [在线实验室](#online-labs) |
| ③ 再深入 | 读 `docs/` 正文，跑 `code/` Demo | [课程地图](#course-map) |

**每周节奏（约 12 周）**

```text
W1–2  Part1 系统与控制     → 项目一
W3–4  Part2 视觉操作       → 项目二
W5–8  Part3 数据与 VLA     → 项目三
W9–10 Part4 RL（可并行）
W11   Part5 VLN            → 项目四
W12   Part6 Agent/世界模型 → 综合答辩
```

---

<span id="online-labs"></span>

## 在线体验 · 六个实验室

无需 GPU / 登录 / API Key：

```bash
cd website
npm ci
npm run start
# http://127.0.0.1:5173
```

| 实验 | 你能做什么 | 时长 | 入口 |
|------|------------|------|------|
| 🦾 机械臂运动学 | 拖目标，看可达 / 不可达与肘部切换 | ~5 min | `/labs/arm` |
| 📈 PD 控制器 | 调 Kp/Kd，看超调与稳定时间 | ~5 min | `/labs/pd` |
| 🌊 动作生成 | 对照 ACT / Diffusion / Flow（教学示意） | ~8 min | `/labs/imitation` |
| 🎞 示范回放 | 逐帧核对位置、速度、夹爪 | ~6 min | `/labs/replay` |
| 🤖 Robot Agent | 指令解析、遮挡重试、歧义拒绝 | ~8 min | `/labs/agent` |
| 🗺 网格导航 | 布置障碍，计算最短路与 SPL | ~8 min | `/labs/nav` |

**两条演示路径**

1. 首页 → 目标拖出工作空间 → 读提示 → 进入 L5 自测  
2. L19 Agent → 打开遮挡 → 观察重试与验证  

站点说明：[`website/README.md`](website/README.md)

---

<span id="quick-start"></span>

## 快速开始

```bash
git clone git@github.com:Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Handbook.git
cd Xbotics-Embodied-AI-Handbook
```

| # | 动作 | 命令 / 链接 |
|---|------|-------------|
| 1 | 读学习指南 | [`docs/learning-guide.md`](docs/learning-guide.md) |
| 2 | 打开目录 | [`docs/SUMMARY.md`](docs/SUMMARY.md) |
| 3 | 启动网站 | `cd website && npm ci && npm run start` |
| 4 | 试跑 L1（无硬件） | 见下方 |

```bash
cd code/lecture01
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python simulation/minimal_reach.py
```

### 仓库地图

```text
Xbotics-Embodied-AI-Handbook/
├── docs/          书稿正文（唯一来源）· learning-guide.md
├── code/          每讲 Demo · vla/ · rl/
├── assets/        配图与演示
├── website/       交互学习站（生成物不覆盖原稿）
├── hardware/      硬件资料
├── references/    开源链接
├── meta/          大纲 · 进度 · 贡献者
├── reports/       盘点 · 测试 · 已知问题
└── templates/     单讲写作模板
```

---

<span id="learning-routes"></span>

## 六条学习路线

```mermaid
flowchart TB
  subgraph routes [选一条走完]
    R1[零基础体验]
    R2[视觉操作]
    R3[数据与 VLA]
    R4[强化学习]
    R5[视觉语言导航]
    R6[Robot Agent]
  end
  R1 --> D1[抓取流程 + 失败分析]
  R2 --> D2[定位与抓放演示]
  R3 --> D3[数据检查 + 策略评测]
  R4 --> D4[控制基线 + 策略对比]
  R5 --> D5[路径与 SPL 评测]
  R6 --> D6[语言任务执行与恢复]
```

| 路线 | 顺序 | 完成作品 |
|------|------|----------|
| 🟢 零基础体验 | L1 → L3 → L5 → L7 | 一次抓取流程和失败分析 |
| 🔵 视觉操作 | L1–L7 | 目标定位与抓放演示 |
| 🟣 数据与 VLA | L8–L13 | 数据检查与策略评测报告 |
| 🟠 强化学习 | L3 → L5 → L14–L16 | 控制基线和策略对比 |
| 🟡 视觉语言导航 | L4 → L17 → L18 | 路径与 SPL 评测 |
| 🔴 Robot Agent | L1 → L7 → L19–L21 | 语言任务执行与恢复记录 |

强化学习也可作为**单独专题路线**。每讲读法：成果预览 → 目标 → 设备 → 原理 → 实验 → 复盘 → 自测（详见学习指南）。

---

## 课堂实绩速览

| Isaac Lab · G1 崎岖地形 | ACT · 抓放闭环 | SAC · G1 走路 |
|:---:|:---:|:---:|
| ![Isaac Lab G1](./assets/figures/lecture05/ref/isaaclab-g1-rough.png) | ![ACT rollout](./assets/figures/lecture10/fig10-3-act-rollout.png) | ![G1 walk](./code/rl/1_rl_basics/result/1_1_g1_walk_rl/g1-walk-sac-strip.png) |

---

<span id="course-map"></span>

## 课程地图（21 讲 · 六大部分）

```mermaid
flowchart LR
  P1[Part1 系统基础<br/>L1–L4] --> P2[Part2 视觉操作<br/>L5–L7]
  P2 --> P3[Part3 端到端/VLA<br/>L8–L13]
  P3 --> P4[Part4 强化学习<br/>L14–L16]
  P4 --> P5[Part5 VLN<br/>L17–L18]
  P5 --> P6[Part6 Agent/世界模型<br/>L19–L21]
```

| 部分 | 讲次 | 核心问题 | 阶段项目 |
|------|------|----------|----------|
| Part 1 系统基础 | L1–L4 | 机器人是闭环，不是一个模型 | 基础控制闭环 |
| Part 2 视觉操作 | L5–L7 | 看见、对准、抓住并恢复 | 视觉定位与模块化抓取 |
| Part 3 端到端 | L8–L13 | Pipeline → Policy / VLA | 端到端操作策略学习 |
| Part 4 强化学习 | L14–L16 | 交互优化：运控与后训练 | 与策略/运控衔接 |
| Part 5 VLN | L17–L18 | 语言驱动导航与评测 | 语言驱动导航评测 |
| Part 6 前沿综合 | L19–L21 | Agent、世界模型、答辩 | 移动+操作综合答辩 |

完整目录：[`docs/SUMMARY.md`](docs/SUMMARY.md)

<details>
<summary><b>第一部分 · L1–L4（点击展开）</b></summary>

| 讲次 | 主题 | 文稿 · 代码 |
|------|------|-------------|
| L1 | 具身智能导论 | [📖](docs/part1-system-basics/01-introduction.md) · [💻](code/lecture01/) |
| L2 | 系统架构与 ROS2 | [📖](docs/part1-system-basics/02-ros2-architecture.md) · [💻](code/lecture02/) |
| L3 | 本体与控制基础 | [📖](docs/part1-system-basics/03-robot-body-control.md) · [💻](code/lecture03/) |
| L4 | 传感器与坐标系 | [📖](docs/part1-system-basics/04-sensors-coordinates.md) · [💻](code/lecture04/) |

</details>

<details>
<summary><b>第二部分 · L5–L7（点击展开）</b></summary>

| 讲次 | 主题 | 文稿 · 代码 |
|------|------|-------------|
| L5 | 仿真与任务搭建 | [📖](docs/part2-vision-manipulation/05-simulation.md) · [💻](code/lecture05/) |
| L6 | 感知与位姿估计 | [📖](docs/part2-vision-manipulation/06-pose-estimation.md) · [💻](code/lecture06/) |
| L7 | 抓取、放置与失败恢复 | [📖](docs/part2-vision-manipulation/07-manipulation-skills.md) · [💻](code/lecture07/) |

</details>

<details>
<summary><b>第三部分 · L8–L13（点击展开）</b></summary>

| 讲次 | 主题 | 文稿 · PDF · 代码 |
|------|------|-------------------|
| L8 | 端到端策略导论 | [📖](docs/part3-end-to-end/08-端到端策略导论.md) · [📄](docs/part3-end-to-end/pdf/第8讲_端到端策略导论.pdf) · [💻](code/vla/1_policy_rollout/) |
| L9 | 操作数据闭环 | [📖](docs/part3-end-to-end/09-操作数据闭环.md) · [📄](docs/part3-end-to-end/pdf/第9讲_操作数据闭环.pdf) · [💻](code/vla/2_data_collection/) |
| L10 | 模仿学习实战 | [📖](docs/part3-end-to-end/10-模仿学习实战.md) · [📄](docs/part3-end-to-end/pdf/第10讲_模仿学习实战.pdf) · [💻](code/vla/3_imitation_learning/) |
| L11 | VLA 模型导览 | [📖](docs/part3-end-to-end/11-VLA模型导览.md) · [📄](docs/part3-end-to-end/pdf/第11讲_VLA模型导览.pdf) · [💻](code/vla/4_vla_inference/) |
| L12 | VLA 微调实战 | [📖](docs/part3-end-to-end/12-VLA微调实战.md) · [📄](docs/part3-end-to-end/pdf/第12讲_VLA微调实战.pdf) · [💻](code/vla/5_vla_finetune/) |
| L13 | VLA 前沿 | [📖](docs/part3-end-to-end/13-VLA前沿.md) · [📄](docs/part3-end-to-end/pdf/第13讲_VLA前沿.pdf) |

</details>

<details>
<summary><b>第四部分 · L14–L16（点击展开）</b></summary>

| 讲次 | 主题 | 文稿 · PDF · 代码 |
|------|------|-------------------|
| L14 | 强化学习入门 | [📖](docs/part4-reinforcement-learning/14-强化学习入门.md) · [📄](docs/part4-reinforcement-learning/pdf/第14讲_强化学习入门.pdf) · [💻](code/rl/1_rl_basics/) |
| L15 | GRPO 后训练 | [📖](docs/part4-reinforcement-learning/15-GRPO后训练.md) · [📄](docs/part4-reinforcement-learning/pdf/第15讲_GRPO后训练.pdf) · [💻](code/rl/2_grpo_posttraining/) |
| L16 | Off-policy 真机 RL | [📖](docs/part4-reinforcement-learning/16-真机强化学习.md) · [📄](docs/part4-reinforcement-learning/pdf/第16讲_真机强化学习.pdf) · [💻](code/rl/3_offpolicy/) |

</details>

<details>
<summary><b>第五–六部分 · L17–L21（点击展开）</b></summary>

| 讲次 | 主题 | 文稿 · 代码 |
|------|------|-------------|
| L17 | VLN 任务与基准 | [📖](docs/part5-vln/17-vln-theory.md) · [💻](code/lecture17/) |
| L18 | VLN 方法与实践 | [📖](docs/part5-vln/18-vln-practice.md) · [💻](code/lecture18/) |
| L19 | Embodied Agent | [📖](docs/part6-agent-world-model/19-embodied-agent.md) · [💻](code/lecture19/) |
| L20 | 世界模型与数据飞轮 | [📖](docs/part6-agent-world-model/20-world-model.md) · [💻](code/lecture20/) |
| L21 | 前沿进展与综合答辩 | [📖](docs/part6-agent-world-model/21-frontier-progress.md) · [💻](code/lecture21/) |

</details>

### 五个阶段项目

| 阶段 | 讲次 | 项目 | 不合格样例 |
|------|------|------|------------|
| 一 | L1–4 | 基础控制闭环 | 只晒成功曲线、不谈超调 |
| 二 | L5–7 | 视觉定位与抓取 | 越界仍下发开环轨迹 |
| 三 | L8–13 | 端到端策略学习 | 把示意截图当模型复现证据 |
| 四 | L17–18 | 语言导航评测 | 失败轨迹仍按成功计分 |
| 五 | L19–21 | 移动+操作答辩 | 把计划文本当执行成功 |

附录：[风格指南](docs/style-guide.md) · [硬件配置](docs/appendix/hardware-setup.md) · [实施原则](docs/appendix/teaching-principles.md) · [学习成果](docs/appendix/learning-outcomes.md)

资源盘点：[`reports/course-inventory.md`](reports/course-inventory.md)

---

## 团队致谢

感谢各 Part 负责人与协同作者。完整署名：[`meta/contributors.md`](meta/contributors.md) · 进度：[`meta/status.md`](meta/status.md)

认领讲次、排期与写稿流程 → [`CONTRIBUTING.md`](CONTRIBUTING.md)

## 相关仓库

| 仓库 | 关系 |
|------|------|
| [Xbotics-Embodied-Guide](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide) | 学习路线与资源导航 |
| [Xbotics-Embodied-AI-Job](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Job) | 具身智能求职 |
| [LeRobot](https://github.com/huggingface/lerobot) | 数据采集与训练框架 |

## 加入社区

<div align="center">

![欢迎加入内测交流群](./assets/community/xbotics-talk-qr-poster.png)

扫码关注公众号 · 加入内测交流群

</div>

## License

MIT — 教学传播与开放协作；与 Embodied-Guide 共用配图时请保留出处。
