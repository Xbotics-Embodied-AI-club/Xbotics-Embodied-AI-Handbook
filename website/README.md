# Xbotics Handbook 网站

交互式学习站：首页、六条路线、21 讲正文、六个可离线实验、五个阶段项目。

## 环境

- Node.js **≥ 20**（开发机当前验证：Node 24 / npm 11）
- 现代浏览器（Chromium / Edge / Firefox / Safari）
- 核心页面**不需要** GPU、登录或 API Key

## 快速开始

```bash
cd website
npm ci
npm run start
```

默认开发地址：<http://127.0.0.1:5173>

## 常用脚本

| 命令 | 作用 |
|------|------|
| `npm run content` | 从仓库原稿生成站点正文与配图副本（**不覆盖** `docs/`） |
| `npm run start` | 生成内容并启动开发服务器 |
| `npm run test` | Vitest 单元测试 |
| `npm run build` | 生产构建到 `dist/` |
| `npm run serve` | 预览 `dist/`（默认 <http://127.0.0.1:4173>） |
| `npm run test:e2e` | Playwright：自动启动 preview，结束后关闭 |

子路径部署示例：

```bash
# Windows PowerShell
$env:VITE_BASE_PATH="/Xbotics-Embodied-AI-Handbook/"; npm run build
```

```bash
# bash
VITE_BASE_PATH=/Xbotics-Embodied-AI-Handbook/ npm run build
```

## 目录约定

- `src/data/`：课程、路线、项目、实验元数据
- `src/experiments/`：实验计算逻辑、界面与测试
- `scripts/generate-content.mjs`：原稿 → `src/generated/` + `public/repo-assets/`
- 生成物不得写回 `docs/`、`code/`、`assets/` 原稿

## 优先体验入口

1. 学习指南 → `/guide`（源稿 `docs/learning-guide.md`）
2. 首页机械臂：拖到不可达区域看提示 → `/labs/arm`
3. L19 Agent：打开遮挡选项 → `/labs/agent`

## 学习路径（摘要）

详见仓库 [`docs/learning-guide.md`](../docs/learning-guide.md)：按背景选六条路线之一 → 每周「导读→实验→Demo→复盘」→ 五个阶段项目交差。
