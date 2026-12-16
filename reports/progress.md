# 阶段进度

**分支**：`feat/handbook-website`  
**对照文档**：`Xbotics-Handbook-Changes.md`  
**日期**：2026-12-14（更新）

## P0 首版

| 项 | 状态 | 说明 |
|----|------|------|
| README 重排 + 可视化 | 完成 | Mermaid 路线图、徽章矩阵、折叠讲次表、三步上手 |
| 完整学习指南 | 完成 | `docs/learning-guide.md` · 站点 `/guide` · SUMMARY 入口 |
| README_EN.md | 完成 | 含 How to learn |
| CONTRIBUTING / meta | 完成 | 排期与认领在贡献指南 |
| website 元数据 / 生成脚本 | 完成 | 不覆盖原稿；指南同步生成 |
| 首页与导航 | 完成 | 含「学习指南」「三步开始」 |
| 21 讲正文接入 | 完成 | 按需分块加载 |
| 六条路线 / 五项目 | 完成 | |
| 搜索与进度 | 完成 | |
| 六个基础实验 | 完成 | |
| 离线冒烟测试 | 完成 | 11 个 Vitest（含 smoke-offline） |
| CI | 完成 | E2E 安装失败不阻断；单元测试必过 |

## 验证命令

```bash
cd website
npm ci
npm run test    # 11 passed
npm run build
npm run start
```

## P1 / P2（未做，见 known-issues）

逐讲深度交互、真实 URDF / LeRobot 数据、模型推理、MuJoCo WASM、多视口人工截图、本机 Playwright 浏览器安装。

## 本阶段主要路径

- `docs/learning-guide.md`
- `website/`（含 `/guide`）
- `README.md` / `README_EN.md`
- `reports/*`
- `.github/workflows/website-ci.yml`
