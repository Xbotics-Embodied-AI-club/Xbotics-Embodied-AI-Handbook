# 测试报告（P0）

**环境**：Windows 10 · Node v24.13.1 · npm 11.8.0  
**分支**：`feat/handbook-website`  
**工作目录**：`website/`  
**时间**：2026-12-14

## 命令与结果

```bash
npm install
npm run test
npm run build
$env:VITE_BASE_PATH="/Xbotics-Embodied-AI-Handbook/"; npm run build
```

| 项 | 结果 | 备注 |
|----|------|------|
| 内容生成 | 通过 | 21 讲均非空；配图引用 362，复制 349，缺失 13（原稿断链） |
| 单元测试 | 通过 | 11/11（含 offline smoke） |
| 生产构建（根路径） | 通过 | 讲次正文按需分块 |
| 子路径构建 | 通过 | `/Xbotics-Embodied-AI-Handbook/` |
| E2E smoke | 阻塞 | `npx playwright install chromium` 本机长时间无输出；CI 已配置自动安装 |
| 多视口人工截图 | 未测 | 见 `reports/screenshots/` |

## 构建体积（根路径，约）

- 主包 `index-*.js` ≈ 943 kB（gzip ≈ 287 kB），含路由与实验 UI  
- 各讲正文独立 chunk（打开讲次时再下载）  
- 首屏不加载全部讲次大模型或视频

## 复测记录

1. 2026-12-14：修复 TypeScript / 动态加载正文后，`npm run test` 与两次 `npm run build` 通过。
