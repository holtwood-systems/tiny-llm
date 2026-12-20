# Agent Note: Dependabot 保持 security-only，并按生态合并安全更新

Status: implemented

## Problem

2026-12-20 复核到本仓有 9 个打开的 Dependabot PR，全部针对 `docs/`
npm 依赖。仓库没有 `dependabot.yml`，这些 PR 不是普通 version updates；
PR 尾部明确写着可通过 Security Alerts 页面禁用 “automated security fix
PRs”，说明噪音来源已经是 security updates。真正的问题不是“安全更新
混杂版本更新”，而是每个间接依赖/依赖链单独开 PR，9 条高重叠小 diff
持续占用评审注意力。

## Decision

新增 `.github/dependabot.yml`：

1. 覆盖现有依赖面：npm `/docs` 与 GitHub Actions `/`。
2. `open-pull-requests-limit: 0` 禁用普通 version updates；安全更新不受
   该限制影响，保持 security-only。
3. 每个生态设置 `applies-to: security-updates`、`patterns: ["*"]` 的
   单一分组，让同生态可用安全修复合并为一个分组 PR。
4. `schedule.interval` 采用 monthly；由于 version updates 已禁用，它
   不是噪音来源，只是 Dependabot 配置必填项与将来重访时的低频率默认值。
5. 现有单独安全 PR 不手工批量关闭；先让 Dependabot 识别分组配置并
   supersede/重组，避免在替代 PR 尚未出现时丢掉安全修复入口。

## Alternatives considered

- **维持无配置现状** — 不增加仓内配置，安全修复仍会到达；但每个漏洞
  单独开 PR，9 个 docs PR 已证明这会形成高噪音、低审阅价值队列，否决。
- **直接关闭 Dependabot 安全修复** — PR 噪音最低；但 docs 依赖仍进入
  GitHub Pages 构建供应链，关闭安全修复只是把风险移出视野，否决。
- **启用 monthly version updates** — 更新更规律且能分组；但仓内文档
  依赖并非常维护产品面，普通版本追逐会重新引入本已决定不做的更新
  噪音，否决。
- **手工一次性合并/关闭现有队列，不写配置** — 能清掉当前积压；但下一
  个安全公告仍会恢复逐个开 PR 的模式，问题会复发，否决。

## Consequences

- **收益**：普通依赖追逐保持关闭；安全修复仍保留，但从“每依赖一 PR”
  降为“每生态尽量一 PR”，评审单位与实际发布面一致。
- **代价**：分组 PR 的 blast radius 比单依赖 PR 大，无法只凭标题判断
  每个漏洞的独立兼容性；需要依靠 docs build/CI 判定整体可合并性。
- **已知上限**：Dependabot 何时重组既有 PR 由 GitHub 服务端决定，仓内
  配置不能保证既有 9 个 PR 立即消失；若替代分组 PR 未出现，需要手工
  逐案处理而不是静默关闭。
- **重访条件**：分组 PR 因依赖冲突长期红、或安全修复延迟到不可接受时，
  重访是否拆分 production/development 或恢复少量 targeted version
  updates。

## Verification

- `python3` + PyYAML 可解析 `.github/dependabot.yml`；配置包含 2 个
  update 块，均为 `open-pull-requests-limit: 0` 且含 security-only 分组。
- `npm run verify-notes` 通过。
- 现有 PR 证据：`gh pr list -R holtwood-systems/tiny-llm --state open`
  显示 9/9 为 Dependabot PR，路径均为 `/docs`。
