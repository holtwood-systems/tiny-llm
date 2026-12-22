# Agent Note: katex 传递依赖漏洞按 tolerable risk 关闭（不强制升级）

Status: implemented

## Problem

Dependabot 报 `docs/package-lock.json` 中 katex `< 0.18.2`（low，
GHSA 原型污染可绕过 trust 限制）。katex 不是直接依赖：它由 mermaid
（`^0.16.47`）传递引入，只在 mermaid 图含数学公式时使用。

升级路径评估（2026-12-22）：

- mermaid 11.x 全线依赖 `katex@^0.16`，补丁只在 0.18.x 线；
- mermaid 12/13 已不再直接依赖 katex，但 `vitepress-plugin-mermaid@2.0.17`
  （最新版）peer 锁定 `mermaid: "10 || 11"`，升 mermaid 会破坏 peer 约束，
  插件行为无上游验证；
- npm `overrides` 强制 katex 0.18 可行但脆弱：把传递依赖钉在 mermaid 声明
  范围之外，未来 install 行为不可预期，属于会在 review 中被质疑的 hack。

## Decision

按 tolerable risk 关闭 Dependabot alert，不强制升级。实际暴露面为零：

- 构建期依赖：katex 只在 docs 静态构建/客户端渲染路径，不进入任何运行时
  产物或服务端攻击面；
- 文档站无不可信输入：全部 Markdown/mermaid 图源由仓内提交控制；
- 漏洞前提苛刻：需要应用中已存在原型污染才能绕过 trust 限制；
- Dependabot alert 仅管理员可见，不构成公开展示风险。

重访触发条件：vitepress-plugin-mermaid 支持 mermaid 12+、或 docs 开始渲染
外部不可信数学输入、或 mermaid 11 线 backport katex 补丁时，重新评估升级。

## Alternatives considered

- **overrides 强制 katex@^0.18.2** — 能立刻消除 alert；但钉住 mermaid 声明
  范围外的版本，future install 脆弱且渲染回归风险由人工逐页验证承担，
  成本远超 low 漏洞的实际风险。
- **升级 mermaid 到 13 并 `--force` 绕过 peer** — 消除 katex 传递链；但插件
  与 mermaid 13 的兼容性无上游保证，docs 图渲染回归风险高，同样得不偿失。
- **保持 alert open 不处理** — 无成本；但安全卫生上等于默认忽略 alert，
  不如显式记录决策理由的可审计关闭。

## Consequences

- **收益**：alert 队列清零且留下可审计的风险决策；避免为 low 漏洞引入
  依赖 hack 或文档渲染回归。
- **代价**：lock 中仍存在有已知 low 漏洞的传递依赖版本；若 mermaid 图未来
  渲染不可信数学输入，本决策需要重访（已写明触发条件）。
- **验证**：alert 状态为 dismissed/tolerable_risk，dismissed_comment 记录
  理由；`npm run verify-notes` 通过。
