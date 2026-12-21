# Agent Note: README 与当前 batch/direct decode 证据同步

Status: implemented

## Problem

2026-11 月底以后，tiny-llm 的默认 paged decode 已变为 direct+split-KV=8，
受限 decode-only 行集合已默认走 batch decode 与 per-B graph bucket，W8A16
权重也完成了 permuted vec4 推广；但 README 首屏仍主要呈现 CUDA Graph
早期证据，既没有说明这些默认路径，也继续引用 280/280 的旧测试快照。
另一个工作区问题是架构专用构建目录 `build-sm120/` 未被 `.gitignore`
覆盖，洁净源码树长期显示未跟踪构建产物。

## Decision

README 只同步已经落地且有证据的当前事实：批量 decode 的适用集合、
direct+split-KV 默认值、permuted vec4/small-M 路径、最新 FFI 与 serving
闭环证据入口，以及受限回落边界；不把 FFI/harness 数字写成生产 Serving
SLO。`.gitignore` 增加架构专用 `build-*/` 目录，保留 `build/` 原有规则，
不删除用户本地构建产物。

## Verification

- `git diff --check` 无输出。
- `npm run verify-notes` 通过：50 篇笔记的树结构、格式和相对链接均有效。

## Alternatives considered

- **只在 evidence-index 维护细节** — 避免 README 过期；但仓库首页是面试
  入口，完全不写当前能力会让最强证据不可见，否决。
- **把最新 kernel 数字直接包装成端到端收益** — 首屏更吸引人；但 kernel、
  FFI harness 与 serving closed-loop 是三种口径，夸大写法违背本仓证据纪律，
  否决。
- **删除本地 `build-sm120/` 而非改 ignore** — 工作区立刻干净；但构建产物
  可能仍有复用价值，且删除用户文件不是必要动作，否决。

## Consequences

- **收益**：仓库首屏、源码默认行为和证据包口径一致；面试官能先看到
  batch/direct decode 主线，同时看到明确回落边界。架构化构建目录不再污染
  `git status`。
- **代价**：README 仍需随默认值变化维护；这里只解决当前漂移，不建立自动
  文档一致性门禁。
