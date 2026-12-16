# 贡献指南

完整署名见 [`meta/contributors.md`](meta/contributors.md)。首页只保留入口与致谢；**认领讲次、内部排期与写稿流程以本文为准**。

## 1. 谁改什么

| 部分 | 主负责 | 可改目录 |
|------|--------|----------|
| 第一部分 L01–L04 | 丛林（翼茗、锦丰） | `docs/part1-*`、`code/lecture01–04` |
| 第二部分 L05–L07 | 育帆（昊旺、志凯、彤彤、宝华） | `docs/part2-*`、`code/lecture05–07` |
| 第三、四部分 L08–L16 | harry（陈老师、诸老师、罗辑） | `docs/part3-*`、`part4-*`、`code/vla`、`code/rl`、`code/platform` |
| 第五部分 L17–L18 | **新梦**（雨浩协同） | `docs/part5-vln/`、`code/lecture17–18` |
| 第六部分 L19、L20–L21 | 雨浩（富平 L19、煜恒 L20） | `docs/part6-agent-world-model/`、`code/lecture19、20–21` |
| 网站体验 | 有兴趣的同学 | `website/`（不得覆盖 `docs/` 原稿） |
| 代码管理 | 志凯 | `code/` 结构、CI、跨讲依赖 |
| 校验 | 乙然 | 全文结构/术语/链接审查 |

跨 Part 修改（如术语统一、SUMMARY 结构）需在大群或 Issue 中先对齐。

## 2. 认领讲次与排期

1. 在 [`meta/status.md`](meta/status.md) 更新负责讲次与当前状态。  
2. 分工细节见 [`meta/contributors.md`](meta/contributors.md)。  
3. 例行进度同步：**每周三 21:00**（乙然提醒，各 Part 负责人汇报）。

| 节点 | 日期 | 负责人 | 交付物 |
|------|------|--------|--------|
| 整体大纲检查 & 编写规划 | **6 月 30 日** | 丛林、木木 | 大纲定稿、分工确认、里程碑 |
| 各部分大纲完成 | **7 月 5 日前** | 丛林、育帆、**新梦**、harry、雨浩 | 各 Part 细纲 |
| 第一版初稿 | **7 月 26 日前** | 全体 | 文稿 + Demo 骨架 + 配图清单 |
| 第一版修改版 | **8 月 2 日前** | 全体 | 根据校验与互审意见修订 |

## 3. 写作风格（必遵）

本课程是**工程实践课**，不是论文综述。

- **完整约定**：[`docs/style-guide.md`](docs/style-guide.md)
- **单讲模板**：[`templates/lecture-template.md`](templates/lecture-template.md)

**推荐节奏**：`提出问题 → 讲清概念 → 跑通 Demo → 分析失败 → 完成作业`

网站课程页建议顺序：成果预览 → 学习目标 → 前置知识与设备 → 核心原理 → 动手实验 → 最小运行示例 → 完整实验 → 指标与失败复盘 → 自测与拓展。阅读难度与复现难度分开标注。

## 4. 网站内容生成规则

```bash
cd website
npm run content   # 或 npm run start / build 时自动执行
```

- 原稿唯一来源：`docs/`  
- 生成输出：`website/src/generated/`、`website/public/repo-assets/`  
- **禁止**把生成内容写回原稿  
- 新增讲次后先更新 `meta/outline.yaml` 与 `website/src/data/course.ts`，再跑生成脚本

## 5. 分支与 PR

```
feat/part1-l02-ros2
fix/lecture06-typo
feat/handbook-website
```

**PR 标题**：`[Part 2 / L06] 位姿估计文稿初稿` 或 `[website] 机械臂实验不可达提示`

**合并前检查**：

- [ ] 符合模板与风格指南  
- [ ] 有硬件 / 无硬件双路径完整（文稿）  
- [ ] 含失败复盘  
- [ ] 外链写入 `references/links.md`  
- [ ] `meta/status.md` 已更新  
- [ ] 网站改动：`cd website && npm ci && npm run test && npm run build`

## 6. 代码规范

```
code/lectureNN/
├── README.md
├── requirements.txt
├── hardware/       # 真机
└── simulation/     # 无硬件必可运行
```

志凯维护 [`scripts/scaffold_code.py`](scripts/scaffold_code.py) 与跨讲公共依赖约定。

## 7. 配图规范

- 本讲专用：`assets/figures/lectureNN/fig-NN-M-英文名.png`
- 与 [Xbotics-Embodied-Guide](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide) 共用图请保留出处
- 图标：⭐ 必看 · 🧪 实作 · 📦 代码 · 🎥 视频

## 8. 校验清单（乙然）

- [ ] 章节编号与 `docs/SUMMARY.md` 一致  
- [ ] 术语与 `meta/outline.yaml`、Embodied-Guide 一致  
- [ ] 每讲有具体课堂任务  
- [ ] 「方法框架」可复用  
- [ ] 作业交付物可检查、可评分  

---

**原则**：先地图后模块；每讲必有 Demo；失败样本与成功同等重要。
