# 课程资源盘点（P0）

> 正文唯一来源：`docs/`。下表为只读盘点；复现状态以各讲 `code/*/README.md` 为准。  
> 「待核实」表示尚未完成授权或环境核验，不计入未经验证的对外宣传数字。

| 讲次 | 正文 | 代码 | PDF | 网站实验 | 阅读/复现难度 | 设备 | 复现状态 |
|------|------|------|-----|----------|---------------|------|----------|
| L1 | `docs/part1-system-basics/01-introduction.md` | `code/lecture01` | — | Agent（关联） | 1 / 1 | CPU | 有最小仿真 Demo |
| L2 | `02-ros2-architecture.md` | `code/lecture02` | — | — | 2 / 2 | CPU · ROS2 可选 | 待核实完整 ROS 环境 |
| L3 | `03-robot-body-control.md` | `code/lecture03` | — | PD | 2 / 2 | CPU | 浏览器实验可用 |
| L4 | `04-sensors-coordinates.md` | `code/lecture04` | — | Arm（关联） | 3 / 2 | CPU | 待核实 |
| L5 | `05-simulation.md` | `code/lecture05` | — | Arm | 2 / 3 | CPU · MuJoCo 可选 | 浏览器 IK 可用；仿真待核实 |
| L6 | `06-pose-estimation.md` | `code/lecture06` | — | — | 3 / 3 | CPU/GPU | 待核实数据与权重授权 |
| L7 | `07-manipulation-skills.md` | `code/lecture07` | — | Agent（关联） | 3 / 3 | 仿真/真机可选 | 待核实 |
| L8 | `08-端到端策略导论.md` | `code/vla/1_policy_rollout` | 有 | Imitation（关联） | 2 / 2 | CPU | 待核实 |
| L9 | `09-操作数据闭环.md` | `code/vla/2_data_collection` | 有 | Replay | 3 / 3 | CPU | 浏览器合成回放可用 |
| L10 | `10-模仿学习实战.md` | `code/vla/3_imitation_learning` | 有 | Imitation | 4 / 4 | GPU 训练 | 示意 ≠ 模型复现 |
| L11 | `11-VLA模型导览.md` | `code/vla/4_vla_inference` | 有 | Agent（关联） | 3 / 4 | GPU | 待核实权重 |
| L12 | `12-VLA微调实战.md` | `code/vla/5_vla_finetune` | 有 | Replay（关联） | 5 / 5 | GPU · 真机可选 | 有课堂结果图；完整复现待核实 |
| L13 | `13-VLA前沿.md` | 无独立 code 目录 | 有 | Imitation（关联） | 5 / 5 | 待核实 | 理论向 |
| L14 | `14-强化学习入门.md` | `code/rl/1_rl_basics` | 有 | PD（关联） | 4 / 4 | GPU 仿真 | 待核实 |
| L15 | `15-GRPO后训练.md` | `code/rl/2_grpo_posttraining` | 有 | Agent（关联） | 5 / 5 | GPU | 部分 adapter 在仓；完整复现待核实 |
| L16 | `16-真机强化学习.md` | `code/rl/3_offpolicy` | 有 | Replay（关联） | 5 / 5 | 真机/仿真 | 待核实 |
| L17 | `17-vln-theory.md` | `code/lecture17` | — | Nav | 3 / 3 | CPU | 浏览器 SPL 可用 |
| L18 | `18-vln-practice.md` | `code/lecture18` | — | Nav | 4 / 4 | CPU / Habitat 可选 | 浏览器网格规划可用 |
| L19 | `19-embodied-agent.md` | `code/lecture19` | — | Agent | 3 / 3 | CPU | 规则 Agent 可用；无云端 LLM |
| L20 | `20-world-model.md` | `code/lecture20` | — | Imitation（关联） | 5 / 5 | GPU | 待核实 |
| L21 | `21-frontier-progress.md` | `code/lecture21` | — | Nav（关联） | 5 / 4 | 综合 | 答辩向 |

## 共享资源

| 路径 | 用途 | 授权备注 |
|------|------|----------|
| `assets/figures/` | 讲次配图 | 社区/论文图需保留出处 |
| `code/assets/` | URDF 等共享模型 | 使用前核对许可证 |
| `hardware/` | 硬件相关资料 | 教学用途 |
| `demo/` | 演示视频 | 大文件可能未入库 |

构建后请核对 `website/src/generated/manifest.json` 中的 `assets.missing`。
