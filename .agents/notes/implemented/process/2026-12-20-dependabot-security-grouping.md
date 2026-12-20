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
5. 现有单独安全 PR 先等待 Dependabot 识别分组配置并 supersede/重组，
   避免在替代修复尚未出现时丢掉安全修复入口；
6. 配置落地后未出现分组 PR，且 GitHub Dependabot Updates API 只触发
   version updates——security-only 条目返回 422，不能用来强制安全更新重组。
   因此对 `/docs` 做一次人工合并安全修复：`npm update` 刷新可在声明范围内
   移动的直接与 transitive 依赖，并用 npm `overrides` 把 VitePress 1.6.4
   内部声明为 vite 5 的传递依赖提升到 vite 6.4.6；vite 5 线没有覆盖全部
   公告的修复，单独升级根依赖也不能消除嵌套 vite 5。
7. 不强迫 katex/mermaid 链升级。完整修复需要 mermaid 12/13 或 katex 0.18，
   超出 mermaid 11 声明范围并与 `vitepress-plugin-mermaid@2.0.17` 的
   `mermaid: 10 || 11` peer 合同冲突。docs 输入是仓内受信静态内容，
   不渲染外部用户输入；因此接受剩余 low 风险，等上游出现兼容修复再处理。
8. Pages workflow 增加 pull_request 触发，但 PR 只安装并构建 docs；
   configure-pages 与 upload artifact 只在非 PR 事件执行，deploy job
   只在非 PR 事件运行。这样 docs 依赖 PR 有真实 build 验证，同时不尝试
   从 PR 部署 Pages。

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
- **升级到 VitePress 2 alpha** — 可原生吸收新 Vite 线；但 2.x 在本仓决策
  时点仍是 alpha，把文档发布面绑到预发布框架比 npm override 的局部越界
  风险更大，否决。
- **升级 mermaid 到 12/13 或直接改写 mermaid 集成** — 可消除 katex 低危
  提醒；但当前插件 peer 只支持 mermaid 10/11，绕过 peer 或重写集成都比
  静态受信文档上的低危收益更大，否决。
- **继续让 Pages 只在 push 后构建** — workflow 更短；但主 CI 不构建 docs，
  docs-only 安全 PR 将只有与 docs 无关的 C++/证据检查，无法判断依赖更新
  是否破坏发布面，否决。

## Consequences

- **收益**：普通依赖追逐保持关闭；安全修复仍保留，但从“每依赖一 PR”
  降为“每生态尽量一 PR”，评审单位与实际发布面一致。
- **代价**：分组 PR 的 blast radius 比单依赖 PR 大，无法只凭标题判断
  每个漏洞的独立兼容性；需要依靠 docs build/CI 判定整体可合并性。
- **已知上限**：Dependabot 何时重组既有 PR 由 GitHub 服务端决定，仓内
  配置不能保证既有 9 个 PR 立即消失；人工合并修复后，被吸收的 PR 逐个
  关闭并注明替代 commit，不静默关闭。
- **残余风险**：katex/mermaid 的 low 提醒仍会在 audit/alert 中存在；这是
  基于受信静态输入与上游兼容性的有意接受，不是遗漏。
- **重访条件**：分组 PR 因依赖冲突长期红、或安全修复延迟到不可接受时，
  重访是否拆分 production/development 或恢复少量 targeted version
  updates。

## Verification

- `python3` + PyYAML 可解析 `.github/dependabot.yml`；配置包含 2 个
  update 块，均为 `open-pull-requests-limit: 0` 且含 security-only 分组。
- `npm run verify-notes` 通过。
- 现有 PR 证据：`gh pr list -R holtwood-systems/tiny-llm --state open`
  显示 9/9 为 Dependabot PR，路径均为 `/docs`。
- 人工合并修复验证：`npm ci` 后 `npm run build` 以 VitePress 1.6.4 +
  vite 6.4.6 完成；lockfile 中 vite 6.4.6、esbuild 0.25.12、vue 3.5.48、
  dompurify 3.5.2、source-map-js 1.3.0、mermaid 11.17.2、
  vitepress-plugin-llms 1.15.0、minimatch 11.0.19、markdown-it 14.3.4、
  js-yaml 5.6.1、terser 5.51.4、brace-expansion 5.1.6。
- 修复后 `npm audit` 为 0 critical / 0 high / 0 moderate，剩余 2 low
  （katex/mermaid 链），与上面的有意接受一致。
- `.github/workflows/pages.yml` 与 `.github/workflows/ci.yml` 可被 PyYAML
  解析；PR 路径触发 build，upload/deploy 均带非 PR guard。
