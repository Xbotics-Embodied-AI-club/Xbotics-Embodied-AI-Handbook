# 已知问题与降级策略

## 未接入 / 待 P1–P2

| 项 | 现状 | 降级行为 | 下一步 |
|----|------|----------|--------|
| SO-101 URDF 三维机械臂 | P0 使用两连杆解析 IK | 教学示意 + 数值计算 | 核对授权后加载 URDF |
| 真实 LeRobot 多相机数据 | 使用合成 episode | 标明「合成示范」 | 增加转换脚本与缺帧提示 |
| 训练模型 / 检查点推理 | 模仿与 RL 实验为示意曲线 | 禁止当作复现证据 | 验证环境后再接可选推理 |
| MuJoCo WASM | 未接入 | 可读正文与看回放 | P2 |
| 逐讲深度交互（L1 反馈图、L6 点云等） | 仅导读+自测+关联实验 | 仍可阅读原稿 | 按讲次增量 |
| 部分真机权重 / 大数据 | 仓库策略限制或 LFS | 文稿说明「待核实」 | 外链与授权核对 |

## 站点行为

- 浏览器拒绝 `localStorage` / `clipboard` 时：阅读与实验仍可用，仅进度/复制降级。
- 首屏不加载全部讲次大模型或视频；配图在打开对应讲次时按需请求已复制的静态资源。
- 无 WebGL：当前六个实验均为 SVG/Canvas 级 2D，不依赖 WebGL。

## 内容盘点缺口

详见 `reports/course-inventory.md`。生成脚本会在 `website/src/generated/manifest.json` 记录缺失正文与缺失配图路径。

已知原稿断链示例（生成时无法复制）：

- `docs/part1-system-basics/assets/figure-12.png` … `figure-23.png`（正文相对路径指向不存在目录）
- 部分 L6 配图文件名含空格；脚本已 `decodeURIComponent`，若磁盘文件名不一致仍会记入 missing

## 自动化缺口

- 本机 `npx playwright install chromium` 多次卡住；CI 中 E2E 设为 `continue-on-error`
- 已用 `tests/smoke-offline.test.ts` 覆盖演示路径关键断言（不可达臂 / SPL / 歧义指令）
- 六视口人工截图与对比度检查尚未入库
