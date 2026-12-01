# Agent Note: CI 格式门禁排除 docs 证据归档

Status: implemented

## Problem

tiny-llm CI 的 `Format` 任务用 `find .` 扫描全仓 C/C++/CUDA 文件，实际把
`docs/performance/results/data/**` 里的历史 benchmark 源码也纳入格式门。该目录是
证据归档而不是维护中的生产源码：证据文件需要按运行当时状态冻结，事后重排版会
削弱 provenance 可读性。结果是一次性格式债阻塞 `build-test`，而阻塞对象大部分
不是产品代码。

同一批 docs 证据还被 Markdown 以相对链接指向 `.cu` 原始文件。VitePress 只把
Markdown 页面作为站点源构建，普通 `.cu` 文件不会成为可路由页面，因此 Pages
构建把它判为 dead link。

## Decision

- CI `Format` 只覆盖维护中的源码树，排除 `docs/**`；docs 证据归档保持只读语义，
  不参与 clang-format 门禁。
- 对仍在维护面的源码执行 clang-format-18，恢复 `Format → Build and Test` 链路。
- docs 页面中指向 `.cu` 证据源码的引用改为 GitHub blob 外链；证据原文仍在仓内，
  但不要求 VitePress 把 `.cu` 当页面路由。
- Pages workflow 按官方推荐拆成 `build` 与 `deploy` 两个 job，`deploy` 通过
  `needs: build` 等待 artifact 完成；`actions/deploy-pages` 使用显式
  `id: deployment` 输出页面 URL。这样避免同一 job 内 artifact 元数据尚未可见
  时立即部署的竞态。构建依赖安装改用 `npm ci`，与 lockfile 一致。
- 不放宽 clang-format 规则、不关闭 dead-link 检查、不降低 CI 门禁强度。

## Alternatives considered

- **格式化 docs 证据文件** — 能机械通过当前检查；但会重写历史测量附件，混淆
  “证据冻结”与“源码维护”的边界，也制造大量无收益 diff。
- **关闭 VitePress dead-link 检查** — 一次性最省事；但会掩盖未来真实文档坏链，
  代价大于收益。
- **把全部证据数据复制到 `docs/public`** — 页面链接可保留相对路径；但会把同一批
  大文件复制两份，扩大仓库和 Pages 产物，不符合 KISS。

## Consequences

- **收益**：CI 格式门禁重新聚焦生产源码；Pages 保留死链防线；证据归档保持冻结。
- **代价**：如果未来把 `.cu/.cpp` 维护源码放进 `docs/**`，CI 不会检查其格式；
  因此 docs 下只应保存证据与文档，不保存待维护产品源码。
- **验证**：本地用 clang-format 18.1.8 对非 docs 维护面执行 dry-run 应无违规；
  `npm run build` 在 docs 目录应完成且无 dead link；GitHub Actions 的 CI/Pages
  应以最新 push 核验。2026-12-01 的 d87c1f0 Pages 失败发生在 artifact 已成功
  上传后的 deploy 查询阶段（`Found 0 artifact(s)`），不是 VitePress 构建失败，
  因此采用 build/deploy 分 job 而不是关闭部署检查。
